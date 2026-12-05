"""Download the pretrained ONNX models (OpenCV Zoo, Apache-2.0) on first use."""
from __future__ import annotations

import logging
import shutil
import urllib.request
from pathlib import Path

from .config import MODEL_URLS

log = logging.getLogger(__name__)


def ensure_models(models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MODEL_URLS.items():
        target = models_dir / filename
        if target.exists() and target.stat().st_size > 10_000:
            continue
        log.info("Downloading %s ...", filename)
        tmp = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        if tmp.stat().st_size < 10_000:  # an LFS pointer or an error page, not a model
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Download of {filename} failed (file too small). URL: {url}")
        tmp.replace(target)
        log.info("Saved %s (%.1f MB)", target, target.stat().st_size / 1e6)
