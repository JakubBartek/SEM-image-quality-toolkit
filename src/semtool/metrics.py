import numpy as np


def psnr(clean: np.ndarray, test: np.ndarray) -> float:
    mse = np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10((test.max() ** 2) / mse)
