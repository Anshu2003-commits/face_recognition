import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.face_engine import DetectedFace, l2_normalize  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeEngine:
    """Stands in for the DNN models: a solid-colour image is 'a face' whose identity is
    its colour (same colour -> same embedding). Black images contain no face."""

    def analyze(self, image):
        if image.mean() < 5:
            return []
        b, g, r = (int(v) for v in image[0, 0])
        vec = np.random.default_rng(b * 65536 + g * 256 + r).standard_normal(128).astype(np.float32)
        h, w = image.shape[:2]
        return [DetectedFace(bbox=(w // 4, h // 4, w // 2, h // 2), score=0.99,
                             landmarks=[(0, 0)] * 5, embedding=l2_normalize(vec))]

    def largest_face(self, image):
        faces = self.analyze(image)
        return faces[0] if faces else None


def make_jpeg(color=(200, 120, 40), size=(120, 160)) -> bytes:
    img = np.full((size[0], size[1], 3), color, dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")


@pytest.fixture
def client(settings):
    app = create_app(settings, engine=FakeEngine())
    with TestClient(app) as c:
        yield c
