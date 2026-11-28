import numpy as np
from skimage.metrics import structural_similarity


def psnr(clean: np.ndarray, test: np.ndarray) -> float:
    """
    Compute the peak signal to noise ratio.
    """
    if clean.shape != test.shape:
        raise ValueError("Image shapes differ")

    mse = np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")

    return float(10 * np.log10(1.0 / mse))


def ssim(clean: np.ndarray, test: np.ndarray) -> float:
    """
    Compute the mean structural similarity index between two images.
    """
    if clean.shape != test.shape:
        raise ValueError("Image shapes differ")

    return float(structural_similarity(clean, test, data_range=1.0))
