"""Persian text post-processing / normalization for OCR output.

OCR engines (and Arabic-script keyboards) commonly emit Arabic letterforms
(ي ك ة), tatweel, diacritics and Arabic-Indic digits. Normalizing before
CER/WER scoring — and before downstream NLP — removes that noise. This is a
small self-contained normalizer in the spirit of Hazm's Normalizer.
"""
from __future__ import annotations

import re
import unicodedata

_CHAR_MAP = {
    "ي": "ی", "ى": "ی", "ئ": "ی",      # Arabic yeh variants -> Persian yeh
    "ك": "ک",                            # Arabic kaf -> Persian kaf
    "ة": "ه", "ۀ": "ه",                  # teh marbuta -> heh
    "ؤ": "و", "إ": "ا", "أ": "ا", "ٱ": "ا",
    "ـ": "",                             # tatweel (kashida)
}
_DIGITS = {**{chr(0x660 + i): str(i) for i in range(10)},   # Arabic-Indic ٠١٢
           **{chr(0x6F0 + i): str(i) for i in range(10)}}   # Persian ۰۱۲
_DIACRITICS = re.compile(r"[ً-ٰٟ]")  # harakat / tanwin
_ZWNJ = "‌"


def normalize_persian(text: str, digits_to_latin: bool = True) -> str:
    """Normalize OCR'd Persian text: letterforms, diacritics, digits, spacing."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in _CHAR_MAP.items():
        text = text.replace(src, dst)
    text = _DIACRITICS.sub("", text)
    if digits_to_latin:
        for src, dst in _DIGITS.items():
            text = text.replace(src, dst)
    # Common OCR spacing errors around the ezafe / plural suffixes: use ZWNJ.
    text = re.sub(r" (ها|های|هایی|ام|ات|اش|مان|تان|شان)(?=[\s.،؛؟!]|$)",
                  _ZWNJ + r"\1", text)
    text = re.sub(r"(می|نمی) ", r"\1" + _ZWNJ, text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([.،؛؟!:])", r"\1", text)
    return text.strip()
