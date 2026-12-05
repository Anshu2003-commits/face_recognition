"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"FACETRACK_{name}", default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(BASE_DIR / "data"))))
    models_dir: Path = field(default_factory=lambda: Path(_env("MODELS_DIR", str(BASE_DIR / "models"))))

    # Detection: YuNet confidence and non-max suppression thresholds
    detection_score: float = float(_env("DETECTION_SCORE", "0.85"))
    nms_threshold: float = float(_env("NMS_THRESHOLD", "0.3"))
    # Largest side an image is resized to before detection (keeps latency predictable)
    max_image_side: int = int(_env("MAX_IMAGE_SIDE", "1280"))
    # Faces smaller than this (in px, shorter bbox side) are ignored
    min_face_size: int = int(_env("MIN_FACE_SIZE", "24"))

    # Recognition: cosine similarity above which two SFace embeddings are the same person.
    # 0.363 is the threshold published with SFace on LFW; we default slightly stricter.
    match_threshold: float = float(_env("MATCH_THRESHOLD", "0.40"))

    # Minimum seconds between two attendance updates for the same person
    attendance_cooldown_s: int = int(_env("ATTENDANCE_COOLDOWN", "60"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "facetrack.db"

    @property
    def faces_dir(self) -> Path:
        return self.data_dir / "faces"

    @property
    def detector_model(self) -> Path:
        return self.models_dir / "face_detection_yunet_2023mar.onnx"

    @property
    def recognizer_model(self) -> Path:
        return self.models_dir / "face_recognition_sface_2021dec.onnx"


MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

settings = Settings()
