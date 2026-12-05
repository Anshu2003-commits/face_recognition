"""Download the YuNet and SFace ONNX models into ./models."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.models import ensure_models  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ensure_models(settings.models_dir)
    for p in (settings.detector_model, settings.recognizer_model):
        print(f"OK  {p.name}  {p.stat().st_size / 1e6:.1f} MB")
