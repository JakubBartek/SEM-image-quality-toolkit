"""Checks on the real NFFA sample in data/raw/.

These tests need the downloaded images (``python -m semtool.fetch_data``) and are
skipped when they are missing, e.g. in CI. Rerun them after fetching more images:
they confirm that the fixed info-bar crop still removes the bar from every image.
"""

from pathlib import Path

import numpy as np
import pytest

from semtool.fetch_data import CATEGORIES, INFO_BAR_HEIGHT, existing_images
from semtool.io import crop_info_bar, load_image

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"

SAMPLE = [p for category in CATEGORIES for p in existing_images(DATA_ROOT / category)]

pytestmark = pytest.mark.skipif(
    not SAMPLE, reason="NFFA sample not downloaded (run: python -m semtool.fetch_data)"
)


def looks_like_info_bar(img: np.ndarray, min_rows: int = 20) -> bool:
    """True if ``min_rows`` consecutive rows are mostly near-white, like the info bar."""
    mostly_white = (img > 240 / 255).mean(axis=1) > 0.6
    run = 0
    for row_is_white in mostly_white:
        run = run + 1 if row_is_white else 0
        if run >= min_rows:
            return True
    return False


@pytest.mark.parametrize("path", SAMPLE, ids=lambda p: f"{p.parent.name}/{p.name[:6]}")
def test_sample_image_loads_as_expected(path):
    img = load_image(path)

    assert img.shape == (768, 1024)
    assert img.dtype == np.float32


@pytest.mark.parametrize("path", SAMPLE, ids=lambda p: f"{p.parent.name}/{p.name[:6]}")
def test_fixed_crop_removes_info_bar(path):
    cropped = crop_info_bar(load_image(path), INFO_BAR_HEIGHT)

    assert cropped.shape == (768 - INFO_BAR_HEIGHT, 1024)
    assert not looks_like_info_bar(cropped)


def test_detector_finds_bar_in_uncropped_images():
    # Guards the check above: if the detector never fired, the crop test would be useless.
    with_bar = sum(looks_like_info_bar(load_image(p)) for p in SAMPLE)

    assert with_bar >= 0.9 * len(SAMPLE)
