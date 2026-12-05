"""Business logic that ties the face engine, the in-memory index and the database together."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings
from .database import Database
from .face_engine import FaceEngine, FaceIndex, crop_face

log = logging.getLogger(__name__)


class EnrollmentError(ValueError):
    pass


@dataclass
class EnrollResult:
    accepted: int
    rejected: list[str]


class FaceService:
    def __init__(self, settings: Settings, engine: FaceEngine, db: Database):
        self.settings = settings
        self.engine = engine
        self.db = db
        self.index = FaceIndex(settings.match_threshold)
        self.index.load(db.all_embeddings())
        settings.faces_dir.mkdir(parents=True, exist_ok=True)
        log.info("Loaded %d embeddings for %d people", len(self.index), db.count_persons())

    # ------------------------------------------------------------------ enrollment
    def enroll(self, person_id: int, images: list[tuple[str, np.ndarray | None]]) -> EnrollResult:
        """Add face samples for a person. Each image must contain a clear face; the largest
        face is used. Samples that look like *someone else already enrolled* are rejected."""
        accepted, rejected = 0, []
        for label, img in images:
            if img is None:
                rejected.append(f"{label}: not a valid image")
                continue
            face = self.engine.largest_face(img)
            if face is None:
                rejected.append(f"{label}: no face detected")
                continue
            match = self.index.search(face.embedding)[0]
            if match.matched and match.person_id != person_id:
                other = self.db.get_person(match.person_id)
                rejected.append(f"{label}: looks like already-enrolled {other['name'] if other else 'someone'}"
                                f" ({match.similarity:.2f})")
                continue
            self.db.add_embedding(person_id, face.embedding)
            self.index.add(person_id, face.embedding)
            avatar = self.settings.faces_dir / f"{person_id}.jpg"
            if not avatar.exists():
                cv2.imwrite(str(avatar), crop_face(img, face.bbox))
            accepted += 1
        return EnrollResult(accepted, rejected)

    def register(self, name: str, employee_id: str, department: str,
                 images: list[tuple[str, np.ndarray | None]]) -> tuple[int, EnrollResult]:
        person_id = self.db.add_person(name, employee_id, department)
        result = self.enroll(person_id, images)
        if result.accepted == 0:
            self.delete(person_id)
            raise EnrollmentError("No usable face found. " + "; ".join(result.rejected))
        return person_id, result

    def delete(self, person_id: int) -> bool:
        self.index.remove_person(person_id)
        (self.settings.faces_dir / f"{person_id}.jpg").unlink(missing_ok=True)
        return self.db.delete_person(person_id)

    # ------------------------------------------------------------------ recognition
    def recognize(self, image: np.ndarray, mark_attendance: bool = False) -> dict:
        t0 = time.perf_counter()
        faces = self.engine.analyze(image)
        matches = self.index.search(np.stack([f.embedding for f in faces])) if faces else []
        names = {p["id"]: p for p in self.db.list_persons()} if faces else {}
        out = []
        for face, match in zip(faces, matches):
            person = names.get(match.person_id) if match.matched else None
            item = {
                "bbox": list(face.bbox),
                "detection_score": round(face.score, 3),
                "similarity": round(match.similarity, 3),
                "matched": person is not None,
                "person_id": person["id"] if person else None,
                "name": person["name"] if person else "Unknown",
                "employee_id": person["employee_id"] if person else None,
                "attendance": None,
            }
            if person and mark_attendance:
                item["attendance"] = self.db.mark_attendance(
                    person["id"], match.similarity, self.settings.attendance_cooldown_s)
            out.append(item)
        return {
            "faces": out,
            "image_size": [image.shape[1], image.shape[0]],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
