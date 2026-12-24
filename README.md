# Persian OCR Pipeline

> **معرفی کوتاه:** پایپ‌لاین OCR اسناد فارسی: پیش‌پردازش تصویر (خاکستری‌سازی، حذف نویز، اصلاح چرخش سند و آستانه‌گذاری اوتسو) با NumPy و PIL، اتصال به Tesseract با زبان فارسی، نرمال‌سازی متن خروجی (حروف عربی به فارسی، نیم‌فاصله، اعداد) و ارزیابی با CER و WER. در محیط ساخت این پروژه Tesseract نصب نبود، پس خروجی OCR در دمو شبیه‌سازی شده و این موضوع شفاف ذکر شده است.

A Persian document OCR pipeline: image preprocessing implemented from
scratch (grayscale, median denoise, projection-profile deskew, Otsu
binarization), a guarded Tesseract (`fas`) integration, Persian text
normalization for OCR post-processing, and CER/WER evaluation.

## What runs where (honest scope)

| Part | Status |
|---|---|
| Preprocessing (Otsu, denoise, skew estimate + deskew) | ✅ runs + tested here (numpy/PIL) |
| Persian normalization (ي/ك -> ی/ک, diacritics, ZWNJ, digits) | ✅ runs + tested |
| CER / WER (Levenshtein-based) | ✅ runs + tested |
| Demo on synthetic rendered Persian documents | ✅ ran here, numbers below |
| Actual Tesseract OCR | ⚠️ wrapper provided (`src/ocr/engine.py`); **not run here** — no `tesseract` binary in this environment. Install `tesseract-ocr` + `tesseract-ocr-fas` and `pytesseract` on your machine |

## Demo results (`scripts/run_demo.py`, `artifacts/metrics.json`)

Four Persian lines were rendered with PIL + Noto Naskh Arabic (proper RTL
shaping via libraqm), degraded with salt-and-pepper noise and a 3.0° skew,
then preprocessed:

| Measurement | Value |
|---|---|
| Applied skew | 3.0° |
| Estimated skew (projection profile) | 3.0° (error 0.0°) |
| Otsu threshold | 164 |
| Ink ratio after preprocessing | 0.0352 |

For the text stage, typical OCR confusions (Arabic letterforms ي/ك, lost
ZWNJ) were **simulated** on the reference text — this exercises the metrics
and normalization only, it is not a Tesseract accuracy measurement:

| Metric | Before normalization | After normalization |
|---|---|---|
| CER | 0.1967 | 0.0055 |
| WER | 0.7500 | 0.0625 |

Normalization fixes letterform/ZWNJ noise almost completely; real OCR errors
(dropped dots, merged letters) would not be fixable this way, which is why
the next step is running real Tesseract on scanned pages.

## Usage

```bash
pip install numpy Pillow pytest
python -m pytest tests/ -q        # 11 tests
python scripts/run_demo.py        # writes artifacts/metrics.json + preprocessed_demo.png

# Real OCR on your machine:
sudo apt install tesseract-ocr tesseract-ocr-fas
pip install pytesseract
python -c "from ocr.engine import ocr_image; ..."   # see src/ocr/engine.py
```

## Project structure

```
src/ocr/    preprocess.py · normalize.py · metrics.py · engine.py (Tesseract wrapper)
scripts/    run_demo.py
tests/      11 tests (Otsu, denoise, skew recovery, normalization, CER/WER)
artifacts/  metrics.json (demo image is generated, not committed)
```

## Limitations / next steps

- Synthetic rendered text is much cleaner than real scans (no bleed-through,
  stamps, handwriting, or mixed-direction tables).
- Skew search is limited to ±10° at 0.5° resolution; no layout/column analysis.
- Next: evaluate Tesseract `fas` vs. a fine-tuned TrOCR/EasyOCR model on a
  small set of real scanned Persian pages, reporting CER before/after
  preprocessing to quantify what preprocessing actually buys.

## License

MIT
