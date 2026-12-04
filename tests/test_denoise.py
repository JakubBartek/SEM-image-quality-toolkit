"""Tests for semtool.denoise on synthetic images (no dataset needed)."""

import numpy as np
import pytest

from semtool.denoise import (
    METHODS,
    STRENGTH_PARAMETER,
    bilateral,
    denoise,
    gaussian,
    median,
    nlm,
)
from semtool.metrics import psnr

H, W = 96, 128
ALL_METHODS = sorted(METHODS)


@pytest.fixture
def clean() -> np.ndarray:
    """Smooth pattern plus a sharp vertical edge, in [0.1, 0.9]."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    smooth = 0.5 + 0.15 * np.sin(x / 7) * np.cos(y / 11)
    edge = np.where(x < W // 2, -0.2, 0.2)
    return (smooth + edge).astype(np.float32)


@pytest.fixture
def noisy(clean) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.clip(clean + rng.normal(0, 0.05, clean.shape), 0, 1).astype(np.float32)


# --- shared output contract -------------------------------------------------


@pytest.mark.parametrize("method", ALL_METHODS)
def test_output_is_float32_same_shape_in_unit_range(noisy, method):
    out = denoise(noisy, method)

    assert out is not None
    assert out.dtype == np.float32
    assert out.shape == noisy.shape
    assert out.min() >= 0.0
    assert out.max() <= 1.0


@pytest.mark.parametrize("method", ALL_METHODS)
def test_accepts_float64_input_and_returns_float32(noisy, method):
    assert denoise(noisy.astype(np.float64), method).dtype == np.float32


@pytest.mark.parametrize("method", ALL_METHODS)
def test_input_is_not_modified(noisy, method):
    original = noisy.copy()

    denoise(noisy, method)

    np.testing.assert_array_equal(noisy, original)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_improves_psnr_over_noisy_input(clean, noisy, method):
    assert psnr(clean, denoise(noisy, method)) > psnr(clean, noisy) + 1.0


@pytest.mark.parametrize("method", ALL_METHODS)
def test_flat_image_stays_flat(method):
    flat = np.full((H, W), 0.4, dtype=np.float32)

    out = denoise(flat, method)

    # uint8 round trips (large-window median, NLM) are exact to half a grey level.
    np.testing.assert_allclose(out, 0.4, atol=0.5 / 255 + 1e-6)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_rejects_non_2d_input(method):
    with pytest.raises(ValueError):
        denoise(np.zeros((H, W, 3), dtype=np.float32), method)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_rejects_integer_input(method):
    with pytest.raises(TypeError):
        denoise(np.zeros((H, W), dtype=np.uint8), method)


# --- dispatch ---------------------------------------------------------------


def test_registry_lists_the_four_methods():
    assert set(METHODS) == {"gaussian", "median", "bilateral", "nlm"}
    assert set(STRENGTH_PARAMETER) == set(METHODS)


@pytest.mark.parametrize(
    ("method", "strength"),
    [("gaussian", 2.0), ("median", 5), ("bilateral", 0.2), ("nlm", 15.0)],
)
def test_strength_sets_the_main_parameter(noisy, method, strength):
    direct = METHODS[method](noisy, **{STRENGTH_PARAMETER[method]: strength})

    np.testing.assert_array_equal(denoise(noisy, method, strength), direct)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_no_strength_uses_method_default(noisy, method):
    np.testing.assert_array_equal(denoise(noisy, method), METHODS[method](noisy))


def test_unknown_method_raises_and_lists_valid_names(noisy):
    with pytest.raises(ValueError, match="nlm"):
        denoise(noisy, "nlmm")


# --- gaussian ---------------------------------------------------------------


def test_gaussian_larger_sigma_smooths_more(noisy):
    assert gaussian(noisy, sigma=3).std() < gaussian(noisy, sigma=1).std()


@pytest.mark.parametrize("sigma", [0, -1])
def test_gaussian_rejects_non_positive_sigma(noisy, sigma):
    with pytest.raises(ValueError):
        gaussian(noisy, sigma=sigma)


# --- median -----------------------------------------------------------------


@pytest.mark.parametrize("ksize", [3, 5, 7, 9])
def test_median_keeps_brightness_for_all_window_sizes(noisy, ksize):
    # ksize > 5 goes through uint8: a wrong conversion turns the image black.
    out = median(noisy, ksize=ksize)

    assert out.mean() == pytest.approx(noisy.mean(), abs=0.02)


def test_median_removes_isolated_outliers():
    img = np.full((H, W), 0.5, dtype=np.float32)
    img[10, 10] = 1.0
    img[50, 70] = 0.0

    np.testing.assert_allclose(median(img, ksize=3), 0.5)


def test_median_accepts_integer_valued_float_ksize(noisy):
    np.testing.assert_array_equal(median(noisy, ksize=5.0), median(noisy, ksize=5))


@pytest.mark.parametrize("ksize", [1, 2, 4, 2.5, -3])
def test_median_rejects_invalid_ksize(noisy, ksize):
    with pytest.raises(ValueError):
        median(noisy, ksize=ksize)


# --- bilateral --------------------------------------------------------------


def test_bilateral_preserves_edges_that_gaussian_blurs():
    # A clean step from 0.2 to 0.8. The jump (0.6) is far above sigma_color (0.1), so the
    # bilateral filter must not mix the two sides; a Gaussian with the same spatial
    # sigma does. This fails if sigma_color is in the wrong units (e.g. 0-255).
    step = np.full((H, W), 0.2, dtype=np.float32)
    step[:, W // 2 :] = 0.8
    near_edge = slice(W // 2 - 3, W // 2 + 3)

    bilateral_error = np.abs(
        bilateral(step, sigma_color=0.1, sigma_space=3)[:, near_edge] - step[:, near_edge]
    )
    gaussian_error = np.abs(gaussian(step, sigma=3)[:, near_edge] - step[:, near_edge])

    assert bilateral_error.max() < 0.01
    assert gaussian_error.max() > 0.1


def test_bilateral_with_huge_sigma_color_acts_like_gaussian(noisy):
    # Sanity check of the units: when every neighbour counts as "similar",
    # the edge-stopping term disappears and only spatial smoothing is left.
    out = bilateral(noisy, sigma_color=100.0, sigma_space=2.0)

    assert np.abs(out - gaussian(noisy, sigma=2.0)).mean() < 0.01


@pytest.mark.parametrize(("sigma_color", "sigma_space"), [(0, 3), (-0.1, 3), (0.1, 0), (0.1, -1)])
def test_bilateral_rejects_non_positive_sigmas(noisy, sigma_color, sigma_space):
    with pytest.raises(ValueError):
        bilateral(noisy, sigma_color=sigma_color, sigma_space=sigma_space)


# --- nlm --------------------------------------------------------------------


def test_nlm_returns_an_image_with_original_brightness(noisy):
    out = nlm(noisy)

    assert out is not None
    assert out.mean() == pytest.approx(noisy.mean(), abs=0.02)


def test_nlm_larger_h_smooths_more(noisy):
    assert nlm(noisy, h=30).std() < nlm(noisy, h=5).std()


def test_nlm_saturates_out_of_range_input_instead_of_wrapping():
    # Values slightly outside [0, 1] must clip in the uint8 conversion, not wrap around.
    img = np.full((H, W), 1.02, dtype=np.float32)
    img[:, : W // 2] = -0.02

    out = nlm(img)

    assert out[:, : W // 4].max() < 0.05
    assert out[:, -W // 4 :].min() > 0.95


@pytest.mark.parametrize("h", [0, -5])
def test_nlm_rejects_non_positive_h(noisy, h):
    with pytest.raises(ValueError):
        nlm(noisy, h=h)
