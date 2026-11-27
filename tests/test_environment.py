"""Smoke tests that the OpenCV/NumPy stack behaves the way the toolkit assumes."""

import cv2
import numpy as np


def test_opencv_filters_float32_images_without_changing_dtype():
    # The toolkit works on float32 images in [0, 1]; OpenCV must keep that dtype.
    rng = np.random.default_rng(0)
    img = rng.random((64, 64), dtype=np.float32)

    out = cv2.GaussianBlur(img, (5, 5), sigmaX=1.0)

    assert out.dtype == np.float32
    assert out.shape == img.shape
    assert out.std() < img.std()  # blurring reduces variance of white noise
