"""Tesseract (Persian, `fas`) integration with guarded imports.

Requires, on the user's machine:
  * the `tesseract` binary with Persian language data
    (Debian/Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-fas`)
  * `pip install pytesseract`
Neither is present in the environment this repo was built in, so the OCR
step itself is not exercised here; preprocessing/normalization/metrics are.
"""
from __future__ import annotations

import shutil

import numpy as np
from PIL import Image

from .normalize import normalize_persian
from .preprocess import preprocess


class OCREngineUnavailable(RuntimeError):
    pass


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_image(image: np.ndarray, lang: str = "fas", psm: int = 6,
              normalize: bool = True) -> dict:
    """Preprocess an image array and OCR it with Tesseract.

    Returns {"text", "raw_text", "preprocessing": {...diagnostics...}}.
    Raises OCREngineUnavailable with setup instructions if Tesseract or
    pytesseract is missing.
    """
    if not tesseract_available():
        raise OCREngineUnavailable(
            "tesseract binary not found. Install it with Persian data, e.g.:\n"
            "  sudo apt install tesseract-ocr tesseract-ocr-fas\n"
            "  pip install pytesseract")
    try:
        import pytesseract
    except ImportError as exc:
        raise OCREngineUnavailable("pytesseract not installed: pip install pytesseract") from exc
    result = preprocess(image)
    raw = pytesseract.image_to_string(
        Image.fromarray(result["binary"]), lang=lang, config=f"--psm {psm}")
    return {"text": normalize_persian(raw) if normalize else raw.strip(),
            "raw_text": raw.strip(),
            "preprocessing": {k: v for k, v in result.items() if k != "binary"}}
