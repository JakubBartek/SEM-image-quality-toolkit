"""Tests for semtool.io: loading, saving and cropping SEM images.

All images are synthetic and written to pytest's tmp_path, so no dataset is needed.
"""

import cv2
import numpy as np
import pytest

from semtool.io import crop_info_bar, load_image, save_image

# Non-square on purpose (rows != cols) so row/column mix-ups show up.
H, W = 48, 64


@pytest.fixture
def gradient() -> np.ndarray:
    """Horizontal ramp from 0 to 1, float32, shape (H, W)."""
    return np.tile(np.linspace(0.0, 1.0, W, dtype=np.float32), (H, 1))


# --- load_image -------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "max_value"),
    [(np.uint8, 255), (np.uint16, 65535)],
)
def test_load_normalizes_by_dtype_range(tmp_path, dtype, max_value):
    raw = np.zeros((H, W), dtype=dtype)
    raw[0, 0] = max_value
    raw[0, 1] = max_value // 2
    path = tmp_path / "img.tif"
    cv2.imwrite(str(path), raw)

    img = load_image(path)

    assert img.dtype == np.float32
    assert img.shape == (H, W)
    assert img[0, 0] == pytest.approx(1.0)
    assert img[0, 1] == pytest.approx((max_value // 2) / max_value)
    assert img.min() == 0.0


def test_load_does_not_stretch_contrast(tmp_path):
    # A dim image must stay dim: normalize by dtype range, not by image min/max.
    raw = np.full((H, W), 100, dtype=np.uint8)
    raw[0, 0] = 120
    path = tmp_path / "dim.png"
    cv2.imwrite(str(path), raw)

    img = load_image(path)

    assert img.max() == pytest.approx(120 / 255)
    assert img.min() == pytest.approx(100 / 255)


@pytest.mark.parametrize("channels", [3, 4])
def test_load_converts_color_to_grayscale(tmp_path, channels):
    raw = np.full((H, W, channels), 128, dtype=np.uint8)
    path = tmp_path / "color.png"
    cv2.imwrite(str(path), raw)

    img = load_image(path)

    assert img.shape == (H, W)
    assert img.dtype == np.float32


def test_load_accepts_str_path(tmp_path):
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), np.zeros((H, W), dtype=np.uint8))

    assert load_image(str(path)).shape == (H, W)


def test_load_handles_non_ascii_path(tmp_path):
    # cv2.imread fails on non-ASCII paths on Windows; load_image must not.
    folder = tmp_path / "próbka_µm"
    folder.mkdir()
    path = folder / "img.png"
    ok, buf = cv2.imencode(".png", np.zeros((H, W), dtype=np.uint8))
    assert ok
    buf.tofile(path)

    assert load_image(path).shape == (H, W)


def test_load_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.tif")


def test_load_corrupt_file_raises_value_error(tmp_path):
    # The file exists, so FileNotFoundError would be misleading.
    path = tmp_path / "corrupt.tif"
    path.write_bytes(b"this is not an image")

    with pytest.raises(ValueError):
        load_image(path)


# --- save_image -------------------------------------------------------------


@pytest.mark.parametrize(
    ("bit_depth", "dtype", "max_value"),
    [(8, np.uint8, 255), (16, np.uint16, 65535)],
)
def test_save_writes_requested_bit_depth(tmp_path, gradient, bit_depth, dtype, max_value):
    path = tmp_path / "out.tif"

    save_image(path, gradient, bit_depth=bit_depth)

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == dtype
    assert raw.shape == (H, W)
    assert raw.min() == 0
    assert raw.max() == max_value


@pytest.mark.parametrize("bit_depth", [8, 16])
@pytest.mark.parametrize("suffix", [".tif", ".png"])
def test_save_load_round_trip(tmp_path, gradient, bit_depth, suffix):
    path = tmp_path / f"out{suffix}"

    save_image(path, gradient, bit_depth=bit_depth)
    loaded = load_image(path)

    # Rounding to the nearest level loses at most half a quantization step.
    step = 1 / (2**bit_depth - 1)
    np.testing.assert_allclose(loaded, gradient, atol=step / 2 + 1e-7)


def test_save_clips_out_of_range_values(tmp_path):
    # Noisy images go slightly below 0 and above 1; they must clip, not wrap around.
    img = np.array([[-0.5, -0.01, 0.5, 1.01, 1.5]], dtype=np.float32)
    path = tmp_path / "clipped.png"

    save_image(path, img, bit_depth=16)

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(raw[0], [0, 0, 32768, 65535, 65535])


def test_save_does_not_modify_input(tmp_path, gradient):
    original = gradient.copy()

    save_image(tmp_path / "out.png", gradient)

    np.testing.assert_array_equal(gradient, original)


def test_save_handles_non_ascii_path(tmp_path, gradient):
    folder = tmp_path / "próbka_µm"
    folder.mkdir()
    path = folder / "out.png"

    save_image(path, gradient)

    assert path.is_file()


@pytest.mark.parametrize("bit_depth", [1, 12, 32])
def test_save_rejects_unsupported_bit_depth(tmp_path, gradient, bit_depth):
    with pytest.raises(ValueError):
        save_image(tmp_path / "out.png", gradient, bit_depth=bit_depth)


# --- crop_info_bar ----------------------------------------------------------


def test_crop_removes_rows_from_bottom():
    img = np.arange(H * W, dtype=np.float32).reshape(H, W)

    cropped = crop_info_bar(img, height=8)

    assert cropped.shape == (H - 8, W)
    np.testing.assert_array_equal(cropped, img[: H - 8])


def test_crop_zero_height_returns_whole_image():
    img = np.ones((H, W), dtype=np.float32)

    assert crop_info_bar(img, height=0).shape == (H, W)


@pytest.mark.parametrize("height", [-1, H, H + 10])
def test_crop_rejects_invalid_height(height):
    img = np.ones((H, W), dtype=np.float32)

    with pytest.raises(ValueError):
        crop_info_bar(img, height=height)
