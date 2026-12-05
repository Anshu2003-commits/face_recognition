"""Integration tests against the real ONNX models (skipped if they are not downloaded)."""
import cv2
import numpy as np
import pytest

from app.config import settings

pytestmark = pytest.mark.skipif(not settings.recognizer_model.exists(),
                                reason="models not downloaded - run scripts/download_models.py")


@pytest.fixture(scope="module")
def engine():
    from app.main import build_engine
    return build_engine(settings)


def test_no_face_in_blank_or_noise(engine):
    assert engine.analyze(np.zeros((480, 640, 3), np.uint8)) == []
    noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    assert engine.analyze(noise) == []


def test_embedding_is_unit_length(engine):
    # alignCrop + feature work on any landmark row, even without a real face
    row = np.array([100, 100, 120, 150, 140, 160, 190, 160, 165, 190, 145, 215, 185, 215, 0.99], np.float32)
    img = np.random.default_rng(1).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    v = engine.embed(img, row)
    assert v.shape == (128,) and abs(np.linalg.norm(v) - 1) < 1e-4


def test_large_image_is_downscaled_without_error(engine):
    big = cv2.resize(np.full((100, 100, 3), 128, np.uint8), (4000, 3000))
    assert engine.detect(big).shape[1] == 15
