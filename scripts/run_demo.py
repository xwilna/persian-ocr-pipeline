"""End-to-end demo on synthetic rendered Persian document images.

Renders Persian lines with PIL (Noto Naskh Arabic if available), degrades
them (salt-and-pepper noise + 3-degree skew), then runs the preprocessing
pipeline and reports skew-estimation error, Otsu threshold and ink ratio.

There is no Tesseract binary in this environment, so OCR output is
*simulated* (typical Arabic-script confusions injected into the reference
text) purely to exercise CER/WER + normalization. Those CER/WER numbers say
nothing about real Tesseract accuracy — see README.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ocr.engine import tesseract_available  # noqa: E402
from ocr.metrics import cer, wer  # noqa: E402
from ocr.normalize import normalize_persian  # noqa: E402
from ocr.preprocess import preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINES = [
    "یادگیری ماشین شاخه‌ای از هوش مصنوعی است",
    "پردازش زبان طبیعی به رایانه کمک می‌کند متن را بفهمد",
    "داده‌های آموزشی کیفیت مدل را تعیین می‌کنند",
    "شبکه‌های عصبی عمیق در بینایی رایانه کاربرد دارند",
]
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def render_document(lines: list[str]) -> tuple[np.ndarray, str]:
    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    img = Image.new("L", (1000, 80 + 70 * len(lines)), color=255)
    draw = ImageDraw.Draw(img)
    if font_path is None:
        # Fallback: synthetic text-like bars (no usable font in this environment).
        rng = np.random.default_rng(0)
        for i in range(len(lines)):
            y = 60 + 70 * i
            x = 900
            while x > 120:
                w = int(rng.integers(30, 90))
                draw.rectangle([x - w, y, x, y + 22], fill=0)
                x -= w + 18
        return np.asarray(img), "synthetic-bars (no font found)"
    font = ImageFont.truetype(font_path, 34)
    for i, line in enumerate(lines):
        try:
            draw.text((950, 50 + 70 * i), line, font=font, fill=0,
                      anchor="ra", direction="rtl", language="fa")
        except Exception:  # libraqm unavailable: shaping may be wrong, still renders
            draw.text((950, 50 + 70 * i), line, font=font, fill=0, anchor="ra")
    return np.asarray(img), font_path


def degrade(image: np.ndarray, skew_deg: float = 3.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    mask = rng.random(noisy.shape)
    noisy[mask < 0.01] = 0        # pepper
    noisy[mask > 0.99] = 255      # salt
    rotated = Image.fromarray(noisy).rotate(skew_deg, resample=Image.BILINEAR, fillcolor=255)
    return np.asarray(rotated)


def simulate_ocr_errors(text: str) -> str:
    """Typical Persian OCR confusions: Arabic letterforms, dropped ZWNJ, digit forms."""
    return (text.replace("ی", "ي").replace("ک", "ك").replace("‌", " ")
                .replace("می‌کند", "مي كند"))


def main():
    reference = "\n".join(LINES)
    clean, font_used = render_document(LINES)
    degraded = degrade(clean, skew_deg=3.0)
    result = preprocess(degraded)
    Image.fromarray(result["binary"]).save(ROOT / "artifacts" / "preprocessed_demo.png")

    simulated = simulate_ocr_errors(reference)
    summary = {
        "data": "synthetic: Persian lines rendered with PIL, then noise + 3.0deg skew",
        "font_used": font_used,
        "tesseract_available": tesseract_available(),
        "applied_skew_deg": 3.0,
        "estimated_skew_deg": result["estimated_skew_deg"],
        "skew_estimation_error_deg": abs(result["estimated_skew_deg"] - 3.0),
        "otsu_threshold": result["otsu_threshold"],
        "ink_ratio_after_preprocessing": round(result["ink_ratio"], 4),
        "ocr_output": "SIMULATED confusions (no Tesseract here) - metrics exercise only",
        "cer_before_normalization": round(cer(reference, simulated), 4),
        "cer_after_normalization": round(cer(normalize_persian(reference),
                                             normalize_persian(simulated)), 4),
        "wer_before_normalization": round(wer(reference, simulated), 4),
        "wer_after_normalization": round(wer(normalize_persian(reference),
                                             normalize_persian(simulated)), 4),
    }
    out = ROOT / "artifacts" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
