"""Tests for semtool.metrics: PSNR and SSIM on float images in [0, 1]."""

import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio

from semtool.metrics import psnr, ssim

H, W = 64, 96


@pytest.fixture
def clean() -> np.ndarray:
    """Smooth 2D pattern in [0, 1] with real structure (SSIM needs more than a ramp)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return (0.5 + 0.4 * np.sin(x / 6) * np.cos(y / 9)).astype(np.float32)


def noisy_version(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1).astype(np.float32)


# --- psnr -------------------------------------------------------------------


def test_psnr_of_identical_images_is_infinite(clean):
    assert psnr(clean, clean.copy()) == float("inf")


@pytest.mark.parametrize(
    ("offset", "expected_db"),
    [(0.1, 20.0), (0.01, 40.0), (0.5, 6.0206)],
)
def test_psnr_matches_hand_calculation(offset, expected_db):
    # Constant error e gives MSE = e^2, so PSNR = 10 * log10(1 / e^2) = -20 * log10(e).
    a = np.full((H, W), 0.2, dtype=np.float32)
    b = a + np.float32(offset)

    assert psnr(a, b) == pytest.approx(expected_db, abs=1e-3)


def test_psnr_matches_scikit_image(clean):
    test = noisy_version(clean, sigma=0.05)

    expected = peak_signal_noise_ratio(clean, test, data_range=1.0)
    assert psnr(clean, test) == pytest.approx(expected, rel=1e-6)


def test_psnr_does_not_depend_on_image_brightness(clean):
    # Same absolute error on a dimmer image must give the same PSNR:
    # the peak is the format's range (1.0), not the test image's maximum.
    error = noisy_version(clean, sigma=0.05) - clean

    bright = psnr(clean, clean + error)
    dim = psnr(clean * 0.5, clean * 0.5 + error)

    assert dim == pytest.approx(bright, rel=1e-6)


def test_psnr_halving_the_error_adds_six_db(clean):
    error = noisy_version(clean, sigma=0.05) - clean

    gain = psnr(clean, clean + error / 2) - psnr(clean, clean + error)

    assert gain == pytest.approx(20 * np.log10(2), abs=1e-3)


def test_psnr_is_finite_for_all_black_test_image(clean):
    result = psnr(clean, np.zeros_like(clean))

    assert np.isfinite(result)
    assert result > 0


def test_psnr_is_symmetric(clean):
    test = noisy_version(clean, sigma=0.05)

    assert psnr(clean, test) == pytest.approx(psnr(test, clean))


def test_psnr_returns_python_float(clean):
    assert type(psnr(clean, noisy_version(clean, sigma=0.05))) is float


@pytest.mark.parametrize("other_shape", [(H, W - 1), (W, H), (H, W, 1), (W,)])
def test_psnr_rejects_shape_mismatch(clean, other_shape):
    # Without a check, NumPy broadcasting would silently compare the wrong pixels.
    with pytest.raises(ValueError):
        psnr(clean, np.zeros(other_shape, dtype=np.float32))


# --- ssim -------------------------------------------------------------------


def test_ssim_of_identical_images_is_one(clean):
    assert ssim(clean, clean.copy()) == pytest.approx(1.0)


def test_ssim_is_below_one_for_noisy_image(clean):
    value = ssim(clean, noisy_version(clean, sigma=0.05))

    assert 0.0 < value < 1.0


def test_ssim_decreases_as_noise_increases(clean):
    values = [ssim(clean, noisy_version(clean, sigma=s)) for s in (0.01, 0.05, 0.2)]

    assert values[0] > values[1] > values[2]


def test_ssim_is_symmetric(clean):
    test = noisy_version(clean, sigma=0.05)

    assert ssim(clean, test) == pytest.approx(ssim(test, clean))


def test_ssim_uses_fixed_unit_data_range(clean):
    # Scaling both images by 0.5 changes contrast relative to the fixed [0, 1] range,
    # so SSIM must change. If it were computed from the images' own range, it would not.
    test = noisy_version(clean, sigma=0.05)

    assert ssim(clean * 0.5, test * 0.5) != pytest.approx(ssim(clean, test))


def test_ssim_returns_python_float(clean):
    assert type(ssim(clean, noisy_version(clean, sigma=0.05))) is float


@pytest.mark.parametrize("other_shape", [(H, W - 1), (W, H)])
def test_ssim_rejects_shape_mismatch(clean, other_shape):
    with pytest.raises(ValueError):
        ssim(clean, np.zeros(other_shape, dtype=np.float32))
