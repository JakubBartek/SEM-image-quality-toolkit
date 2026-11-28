"""Tests for semtool.simulate.add_noise: Poisson shot noise plus Gaussian read noise."""

import numpy as np
import pytest

from semtool.simulate import add_noise

H, W = 48, 64


@pytest.fixture
def gradient() -> np.ndarray:
    """Horizontal ramp from 0 to 1, float32, shape (H, W)."""
    return np.tile(np.linspace(0.0, 1.0, W, dtype=np.float32), (H, 1))


def flat(value: float, size: int = 512) -> np.ndarray:
    """Constant image; large enough for stable sample statistics."""
    return np.full((size, size), value, dtype=np.float32)


# --- output contract --------------------------------------------------------


def test_output_is_float32_with_same_shape(gradient):
    out = add_noise(gradient, rng=0)

    assert out.dtype == np.float32
    assert out.shape == gradient.shape


def test_output_is_float32_for_float64_input(gradient):
    assert add_noise(gradient.astype(np.float64), rng=0).dtype == np.float32


def test_output_stays_in_unit_range_even_when_very_noisy(gradient):
    # Low peak and high read noise push many values past 0 and 1 before clipping.
    out = add_noise(gradient, peak=5, read_sigma=0.3, rng=0)

    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_input_is_not_modified(gradient):
    original = gradient.copy()

    add_noise(gradient, rng=0)

    np.testing.assert_array_equal(gradient, original)


# --- reproducibility --------------------------------------------------------


def test_same_seed_gives_identical_output(gradient):
    np.testing.assert_array_equal(add_noise(gradient, rng=42), add_noise(gradient, rng=42))


def test_different_seeds_give_different_output(gradient):
    assert not np.array_equal(add_noise(gradient, rng=1), add_noise(gradient, rng=2))


def test_accepts_generator_and_advances_it(gradient):
    rng = np.random.default_rng(0)

    first = add_noise(gradient, rng=rng)
    second = add_noise(gradient, rng=rng)

    # Same generator, consumed twice: two independent noise realizations.
    assert not np.array_equal(first, second)


def test_generator_matches_equivalent_seed(gradient):
    from_seed = add_noise(gradient, rng=7)
    from_generator = add_noise(gradient, rng=np.random.default_rng(7))

    np.testing.assert_array_equal(from_seed, from_generator)


# --- noise statistics -------------------------------------------------------
# On a flat image of brightness x (far from 0 and 1, so clipping is negligible):
#   mean     = x                          (both noise sources are unbiased)
#   variance = x / peak + read_sigma**2   (Poisson variance = mean, in [0, 1] units)


@pytest.mark.parametrize(
    ("peak", "read_sigma"),
    [(100.0, 0.0), (1000.0, 0.02), (50.0, 0.05)],
)
def test_noise_mean_and_variance_match_model(peak, read_sigma):
    x = 0.5
    out = add_noise(flat(x), peak=peak, read_sigma=read_sigma, rng=0)

    expected_var = x / peak + read_sigma**2
    assert out.mean() == pytest.approx(x, abs=1e-3)
    assert out.var() == pytest.approx(expected_var, rel=0.03)


def test_higher_peak_means_less_noise():
    # More electrons per pixel (longer dwell time) -> higher SNR.
    stds = [add_noise(flat(0.5), peak=p, read_sigma=0.0, rng=0).std() for p in (10, 100, 1000)]

    assert stds[0] > stds[1] > stds[2]


def test_shot_noise_alone_is_quantized_to_electron_counts():
    # Without read noise every pixel is (integer count) / peak.
    peak = 20.0
    out = add_noise(flat(0.5, size=64), peak=peak, read_sigma=0.0, rng=0)

    counts = out * peak
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-4)


def test_black_pixels_have_no_shot_noise():
    # No signal, no electrons: Poisson(0) is always 0.
    out = add_noise(flat(0.0, size=64), peak=100, read_sigma=0.0, rng=0)

    assert np.all(out == 0.0)


# --- input validation -------------------------------------------------------


@pytest.mark.parametrize("bad_value", [-0.01, 1.01])
def test_rejects_values_outside_unit_range(gradient, bad_value):
    img = gradient.copy()
    img[0, 0] = bad_value

    with pytest.raises(ValueError):
        add_noise(img, rng=0)


def test_rejects_integer_images():
    # A raw uint8 image must go through io.load_image first.
    img = np.zeros((H, W), dtype=np.uint8)

    with pytest.raises(TypeError):
        add_noise(img, rng=0)


@pytest.mark.parametrize("peak", [0.0, -10.0])
def test_rejects_non_positive_peak(gradient, peak):
    with pytest.raises(ValueError):
        add_noise(gradient, peak=peak, rng=0)


def test_rejects_negative_read_sigma(gradient):
    with pytest.raises(ValueError):
        add_noise(gradient, read_sigma=-0.01, rng=0)


def test_zero_read_sigma_is_allowed(gradient):
    add_noise(gradient, read_sigma=0.0, rng=0)
