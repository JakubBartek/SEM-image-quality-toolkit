"""Denoising filters for SEM images.

Every filter takes and returns a 2D float32 image in [0, 1]; conversions that a filter
needs internally (e.g. NLM only accepts uint8) happen inside its wrapper. Each method
has one main parameter, its "strength", so benchmarks and the CLI can treat all
methods the same way through :func:`denoise`.

Defaults are reasonable starting points, not tuned values; the denoising benchmark
picks the best strength per method and noise level.
"""

from collections.abc import Callable

import cv2
import numpy as np


def _check_image(img: np.ndarray) -> np.ndarray:
    """Validate a 2D float image and return it as float32 (no copy if already float32)."""
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}")
    if not np.issubdtype(img.dtype, np.floating):
        raise TypeError(f"Expected a float image in [0, 1], got dtype {img.dtype}")
    return img.astype(np.float32, copy=False)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """[0, 1] float -> uint8. Clip first so out-of-range values saturate instead of wrapping."""
    return np.round(np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def _from_uint8(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255


def gaussian(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian blur. ``sigma`` is the standard deviation in pixels."""
    img = _check_image(img)
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    # Kernel size (0, 0) lets OpenCV derive it from sigma.
    return cv2.GaussianBlur(img, (0, 0), sigma)


def median(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter over a ``ksize`` x ``ksize`` window (odd, >= 3)."""
    img = _check_image(img)
    if ksize != int(ksize) or ksize < 3 or int(ksize) % 2 == 0:
        raise ValueError(f"ksize must be an odd integer >= 3, got {ksize}")
    ksize = int(ksize)
    # OpenCV supports float32 only for ksize 3 and 5; larger windows need uint8.
    if ksize <= 5:
        return cv2.medianBlur(img, ksize)
    return _from_uint8(cv2.medianBlur(_to_uint8(img), ksize))


def bilateral(img: np.ndarray, sigma_color: float = 0.1, sigma_space: float = 3.0) -> np.ndarray:
    """Edge-preserving bilateral filter.

    ``sigma_color`` is in image intensity units, so on [0, 1] images useful values are
    about 0.05-0.3 (the 25-75 seen in tutorials are for 0-255 images and turn the
    filter into a plain Gaussian blur). ``sigma_space`` is in pixels.
    """
    img = _check_image(img)
    if sigma_color <= 0:
        raise ValueError(f"sigma_color must be > 0, got {sigma_color}")
    if sigma_space <= 0:
        raise ValueError(f"sigma_space must be > 0, got {sigma_space}")
    # d=-1: neighbourhood diameter is derived from sigma_space.
    return cv2.bilateralFilter(img, -1, sigma_color, sigma_space)


def nlm(
    img: np.ndarray, h: float = 10.0, template_window: int = 7, search_window: int = 21
) -> np.ndarray:
    """Non-local means (``cv2.fastNlMeansDenoising``).

    OpenCV's implementation needs uint8 input, so ``h`` (filter strength) is in 0-255
    units; a good value is close to the noise standard deviation in those units.
    """
    img = _check_image(img)
    if h <= 0:
        raise ValueError(f"h must be > 0, got {h}")
    out = cv2.fastNlMeansDenoising(_to_uint8(img), None, h, template_window, search_window)
    return _from_uint8(out)


METHODS: dict[str, Callable[..., np.ndarray]] = {
    "gaussian": gaussian,
    "median": median,
    "bilateral": bilateral,
    "nlm": nlm,
}

# The parameter that ``strength`` sets for each method.
STRENGTH_PARAMETER: dict[str, str] = {
    "gaussian": "sigma",
    "median": "ksize",
    "bilateral": "sigma_color",
    "nlm": "h",
}

# Strengths tuned by benchmarks/denoise_benchmark.py (best median PSNR over the 50-image
# NFFA sample) for each simulated noise level, named by detected electrons per pixel at
# full brightness: heavy = 10, medium = 30, light = 100. See "Results: denoising" in the
# README. Used as the CLI's defaults.
NOISE_LEVELS: tuple[str, ...] = ("light", "medium", "heavy")

TUNED_STRENGTH: dict[str, dict[str, float]] = {
    "light": {"gaussian": 1.0, "median": 5, "bilateral": 0.15, "nlm": 20.0},
    "medium": {"gaussian": 1.5, "median": 5, "bilateral": 0.4, "nlm": 30.0},
    "heavy": {"gaussian": 2.0, "median": 7, "bilateral": 1.0, "nlm": 45.0},
}


def denoise(img: np.ndarray, method: str, strength: float | None = None) -> np.ndarray:
    """Denoise ``img`` with ``method``; ``strength`` sets that method's main parameter.

    ``strength`` means ``sigma`` (gaussian, pixels), ``ksize`` (median, odd integer),
    ``sigma_color`` (bilateral, intensity units) or ``h`` (nlm, 0-255 units). If it
    is None, the method's default is used.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {sorted(METHODS)}")
    func = METHODS[method]
    if strength is None:
        return func(img)
    return func(img, **{STRENGTH_PARAMETER[method]: strength})
