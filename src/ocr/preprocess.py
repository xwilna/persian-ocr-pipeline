"""Image preprocessing for OCR, implemented with numpy + PIL only.

Pipeline: grayscale -> median denoise -> skew estimation (projection
profile) -> deskew -> Otsu binarization. Each step is a pure function on
numpy arrays so it can be unit-tested without an OCR engine.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """RGB/RGBA uint8 array -> grayscale uint8 (ITU-R 601-2 luma)."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    rgb = arr[..., :3].astype(float)
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's threshold: maximizes between-class variance of the histogram."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    prob = hist / hist.sum()
    omega = np.cumsum(prob)                       # class probabilities
    mu = np.cumsum(prob * np.arange(256))         # class means * omega
    mu_total = mu[-1]
    denom = omega * (1 - omega)
    sigma_b2 = np.where(denom > 0, (mu_total * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0)
    return int(np.argmax(sigma_b2))


def binarize(gray: np.ndarray, threshold: int | None = None) -> np.ndarray:
    """Threshold to a binary image: ink = 0 (black), paper = 255 (white)."""
    thr = otsu_threshold(gray) if threshold is None else threshold
    return np.where(gray > thr, 255, 0).astype(np.uint8)


def median_denoise(gray: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Median filter (salt-and-pepper removal), pure numpy via stride tricks."""
    if kernel % 2 == 0:
        raise ValueError("kernel must be odd")
    pad = kernel // 2
    padded = np.pad(gray, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel, kernel))
    return np.median(windows.reshape(*gray.shape, kernel * kernel), axis=-1).astype(np.uint8)


def _projection_score(binary: np.ndarray, angle_deg: float) -> float:
    """Variance of the horizontal projection profile after rotating by angle.

    Text lines aligned horizontally produce sharp peaks/valleys -> high variance.
    """
    rotated = Image.fromarray(binary).rotate(
        angle_deg, resample=Image.BILINEAR, fillcolor=255)
    ink = (np.asarray(rotated) < 128).astype(float)
    profile = ink.sum(axis=1)
    return float(np.var(profile))


def estimate_skew_angle(binary: np.ndarray, max_angle: float = 10.0,
                        step: float = 0.5) -> float:
    """Estimate document skew (degrees) by maximizing projection-profile variance.

    Returns the angle the document is skewed by; deskew by rotating by the
    negative of this value... note PIL rotates counter-clockwise for positive
    angles, and the search below directly finds the *correction* angle, so
    the returned skew is its negation.
    """
    angles = np.arange(-max_angle, max_angle + step, step)
    scores = [_projection_score(binary, a) for a in angles]
    correction = float(angles[int(np.argmax(scores))])
    return -correction


def deskew(binary: np.ndarray, skew_angle: float) -> np.ndarray:
    """Rotate the image back by the estimated skew angle."""
    return np.asarray(Image.fromarray(binary).rotate(
        -skew_angle, resample=Image.BILINEAR, fillcolor=255))


def preprocess(image: np.ndarray, denoise: bool = True, correct_skew: bool = True) -> dict:
    """Full preprocessing pipeline. Returns the binary image plus diagnostics."""
    gray = to_grayscale(image)
    if denoise:
        gray = median_denoise(gray)
    thr = otsu_threshold(gray)
    binary = binarize(gray, thr)
    skew = estimate_skew_angle(binary) if correct_skew else 0.0
    if correct_skew and abs(skew) >= 0.5:
        binary = binarize(deskew(binary, skew), 128)
    return {"binary": binary, "otsu_threshold": thr, "estimated_skew_deg": skew,
            "ink_ratio": float((binary < 128).mean())}
