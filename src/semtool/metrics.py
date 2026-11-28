import numpy as np
from skimage.metrics import structural_similarity


def psnr(clean: np.ndarray, test: np.ndarray) -> float:
    mse = np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((test.max() ** 2) / mse)


def ssim(clean: np.ndarray, test: np.ndarray) -> float:
    return structural_similarity(clean, test, data_range=1.0)
