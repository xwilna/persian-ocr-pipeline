import numpy as np
from PIL import Image

from ocr.preprocess import (binarize, estimate_skew_angle, median_denoise,
                            otsu_threshold, preprocess, to_grayscale)


def make_document(skew_deg=0.0):
    img = np.full((400, 800), 255, dtype=np.uint8)
    for i in range(5):  # text-like horizontal bars
        img[50 + 60 * i:72 + 60 * i, 80:720] = 0
    if skew_deg:
        img = np.asarray(Image.fromarray(img).rotate(
            skew_deg, resample=Image.BILINEAR, fillcolor=255))
    return img


def test_grayscale_of_white_and_black():
    assert to_grayscale(np.full((4, 4, 3), 255, np.uint8)).max() == 255
    assert to_grayscale(np.zeros((4, 4, 3), np.uint8)).max() == 0


def test_otsu_separates_bimodal_image():
    img = np.concatenate([np.full(500, 30), np.full(500, 220)]).astype(np.uint8).reshape(25, 40)
    thr = otsu_threshold(img)
    assert 30 <= thr < 220
    binary = binarize(img, thr)
    assert set(np.unique(binary)) == {0, 255}


def test_median_denoise_removes_salt_and_pepper():
    img = np.full((50, 50), 200, dtype=np.uint8)
    img[10, 10] = 0
    img[30, 30] = 255
    cleaned = median_denoise(img)
    assert cleaned[10, 10] == 200 and cleaned[30, 30] == 200


def test_skew_estimation_recovers_applied_angle():
    for applied in (-4.0, 3.0):
        estimated = estimate_skew_angle(binarize(make_document(applied)))
        assert abs(estimated - applied) <= 1.0


def test_preprocess_returns_diagnostics():
    result = preprocess(make_document(2.0))
    assert result["binary"].shape == (400, 800)
    assert 0 < result["ink_ratio"] < 0.5
    assert abs(result["estimated_skew_deg"] - 2.0) <= 1.0
