"""Face detection, alignment, embedding and matching.

Pipeline
--------
1. **Detection**  - YuNet (CNN, ~0.3 MB) returns bounding boxes + 5 facial landmarks.
2. **Alignment**  - landmarks are used to warp each face to a canonical 112x112 crop.
3. **Embedding**  - SFace (MobileFaceNet backbone, ArcFace-style loss) maps the crop to a
                    128-d vector; we L2-normalise it so cosine similarity is a dot product.
4. **Matching**   - the query vector is compared against every enrolled vector in one
                    matrix multiply; the best per-person score above a threshold wins.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

EMBEDDING_DIM = 128

try:  # silence harmless DNN backend warnings printed by some OpenCV builds
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]          # x, y, w, h in original-image pixels
    score: float                             # detector confidence
    landmarks: list[tuple[int, int]]         # right eye, left eye, nose, mouth R, mouth L
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def area(self) -> int:
        return self.bbox[2] * self.bbox[3]


@dataclass
class Match:
    person_id: int | None
    similarity: float

    @property
    def matched(self) -> bool:
        return self.person_id is not None


class FaceEngine:
    """Thread-safe wrapper around OpenCV's YuNet detector and SFace recognizer."""

    def __init__(self, detector_path: str, recognizer_path: str, *, score_threshold: float = 0.85,
                 nms_threshold: float = 0.3, max_side: int = 1280, min_face_size: int = 24):
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), score_threshold, nms_threshold, 5000)
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self._max_side = max_side
        self._min_face = min_face_size
        # OpenCV DNN nets keep internal buffers, so calls must be serialised.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ detection
    def detect(self, image: np.ndarray) -> np.ndarray:
        """Return raw YuNet rows (N x 15) in original-image coordinates."""
        h, w = image.shape[:2]
        scale = min(1.0, self._max_side / max(h, w))
        work = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image
        with self._lock:
            self._detector.setInputSize((work.shape[1], work.shape[0]))
            _, faces = self._detector.detect(work)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        faces = faces.copy()
        faces[:, :14] /= scale
        keep = np.minimum(faces[:, 2], faces[:, 3]) >= self._min_face
        return faces[keep]

    # ------------------------------------------------------------------ embedding
    def embed(self, image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        with self._lock:
            aligned = self._recognizer.alignCrop(image, face_row)
            feat = self._recognizer.feature(aligned)
        return l2_normalize(feat.flatten().astype(np.float32))

    def analyze(self, image: np.ndarray, *, with_embeddings: bool = True) -> list[DetectedFace]:
        results = []
        for row in self.detect(image):
            x, y, w, h = (int(round(v)) for v in row[:4])
            lms = [(int(row[4 + 2 * i]), int(row[5 + 2 * i])) for i in range(5)]
            face = DetectedFace(bbox=(x, y, w, h), score=float(row[14]), landmarks=lms)
            if with_embeddings:
                face.embedding = self.embed(image, row)
            results.append(face)
        return results

    def largest_face(self, image: np.ndarray) -> DetectedFace | None:
        faces = self.analyze(image)
        return max(faces, key=lambda f: f.area) if faces else None


def l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


class FaceIndex:
    """In-memory gallery of enrolled embeddings with vectorised nearest-neighbour search.

    Each person may have several embeddings (different angles / lighting); a query is
    scored against all of them and the person's best score is used.
    """

    def __init__(self, threshold: float):
        self.threshold = threshold
        self._lock = threading.RLock()
        self._vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self._owners = np.empty((0,), dtype=np.int64)

    def __len__(self) -> int:
        return len(self._owners)

    def load(self, rows: list[tuple[int, np.ndarray]]) -> None:
        with self._lock:
            if rows:
                self._owners = np.array([pid for pid, _ in rows], dtype=np.int64)
                self._vectors = l2_normalize(np.stack([v for _, v in rows]).astype(np.float32))
            else:
                self._owners = np.empty((0,), dtype=np.int64)
                self._vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    def add(self, person_id: int, vector: np.ndarray) -> None:
        with self._lock:
            self._vectors = np.vstack([self._vectors, l2_normalize(vector)[None, :]])
            self._owners = np.append(self._owners, person_id)

    def remove_person(self, person_id: int) -> None:
        with self._lock:
            keep = self._owners != person_id
            self._vectors, self._owners = self._vectors[keep], self._owners[keep]

    def search(self, queries: np.ndarray) -> list[Match]:
        """Match a batch of query embeddings (Q x 128). Returns one Match per query."""
        queries = np.atleast_2d(queries).astype(np.float32)
        with self._lock:
            if len(self._owners) == 0:
                return [Match(None, 0.0) for _ in range(len(queries))]
            sims = l2_normalize(queries) @ self._vectors.T          # Q x N cosine similarities
            owners = self._owners
        best = sims.argmax(axis=1)
        out = []
        for qi, gi in enumerate(best):
            score = float(sims[qi, gi])
            out.append(Match(int(owners[gi]) if score >= self.threshold else None, score))
        return out


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def crop_face(image: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.25,
              size: int = 160) -> np.ndarray:
    """Square, padded crop around a face - used for avatar thumbnails."""
    x, y, w, h = bbox
    side = int(max(w, h) * (1 + pad))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, image.shape[1]), min(y0 + side, image.shape[0])
    crop = image[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size)) if crop.size else crop
