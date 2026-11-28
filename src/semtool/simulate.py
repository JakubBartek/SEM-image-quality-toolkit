import numpy as np


def add_noise(
    img: np.ndarray,
    peak: float = 100.0,
    read_sigma: float = 0.01,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """
    Poisson shot noise with peak electrons at brightness 1.0,
    plus Gaussian read noise in [0, 1] units.
    """
    if img.max() > 1 or img.min() < 0:
        raise ValueError("Image values must be in [0, 1]")
    if not np.issubdtype(img.dtype, np.floating):
        raise TypeError("Image must be floating type")
    if peak <= 0:
        raise ValueError("Peak must be > 0")
    if read_sigma < 0:
        raise ValueError("Read sigma must be >= 0")

    rng = np.random.default_rng(rng)
    lam = img * peak

    # Shot noise
    counts = rng.poisson(lam).astype(np.float32)

    # Normalize
    shot = counts / peak

    # Read noise
    shot_gaus = shot + rng.normal(0, read_sigma, shot.shape)

    return np.clip(shot_gaus, 0, 1).astype(np.float32)
