import pytest

from ocr.metrics import cer, levenshtein, wer
from ocr.normalize import normalize_persian


def test_arabic_letterforms_become_persian():
    assert normalize_persian("يك كتاب") == "یک کتاب"


def test_diacritics_and_tatweel_removed():
    assert normalize_persian("کِتــاب") == "کتاب"


def test_persian_digits_become_latin():
    assert normalize_persian("سال ۱۴۰۳") == "سال 1403"


def test_zwnj_restored_for_prefix_and_plural():
    assert normalize_persian("می شود") == "می‌شود"
    assert normalize_persian("کتاب ها") == "کتاب‌ها"


def test_levenshtein_known_values():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "abc") == 0


def test_cer_wer_known_values():
    assert cer("کتاب", "کتاب") == 0.0
    assert cer("abcd", "abxd") == pytest.approx(0.25)
    assert wer("یک دو سه", "یک دو") == pytest.approx(1 / 3)
    assert cer("", "") == 0.0 and wer("", "x") == 1.0
