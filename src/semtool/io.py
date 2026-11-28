"""Image I/O for SEM images.

Everything inside the toolkit works on 2D grayscale ``float32`` arrays with values in
[0, 1]. This module is the only place that deals with file formats and integer dtypes.
"""

from pathlib import Path

import cv2
import numpy as np

_DTYPE_FOR_BIT_DEPTH = {8: np.uint8, 16: np.uint16}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as a 2D grayscale float32 array in [0, 1].

    Integer images are scaled by their dtype's range (255 for 8-bit, 65535 for
    16-bit), not by their own min/max, so relative brightness is preserved.
    Color images are converted to grayscale.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    # imdecode(np.fromfile(...)) instead of imread: imread fails on non-ASCII
    # paths on Windows.
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")

    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)

    if img.dtype not in (np.uint8, np.uint16):
        raise TypeError(f"Unsupported image dtype {img.dtype} in {path}")

    return img.astype(np.float32) / np.iinfo(img.dtype).max


def save_image(path: str | Path, img: np.ndarray, bit_depth: int = 16) -> None:
    """Save a float image in [0, 1] as an 8- or 16-bit integer image.

    Values outside [0, 1] are clipped (not wrapped), then scaled to the full
    range of the bit depth and rounded. The file format follows the suffix.
    """
    dtype = _DTYPE_FOR_BIT_DEPTH.get(bit_depth)
    if dtype is None:
        raise ValueError(f"bit_depth must be 8 or 16, got {bit_depth}")

    max_value = np.iinfo(dtype).max
    out = np.round(np.clip(img, 0.0, 1.0) * max_value).astype(dtype)

    # imencode + tofile instead of imwrite, for the same non-ASCII path reason.
    path = Path(path)
    ok, buffer = cv2.imencode(path.suffix, out)
    if not ok:
        raise OSError(f"Could not encode image as {path.suffix!r}: {path}")
    buffer.tofile(path)


def crop_info_bar(img: np.ndarray, height: int) -> np.ndarray:
    """Remove the SEM info bar: the bottom ``height`` rows of the image.

    Returns a view of the input, not a copy.
    """
    rows = img.shape[0]
    if not 0 <= height < rows:
        raise ValueError(f"height must be in [0, {rows}), got {height}")

    return img[: rows - height]
