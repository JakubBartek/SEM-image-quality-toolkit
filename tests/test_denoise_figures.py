"""Tests for benchmarks/denoise_figures.py, using a quick benchmark run on synthetic data."""

import cv2
import numpy as np
import pytest

from benchmarks import denoise_benchmark
from benchmarks.denoise_figures import (
    THEMES,
    format_strength,
    main,
    most_textured_window,
    read_summary,
    tuning_curves,
)
from semtool.fetch_data import INFO_BAR_HEIGHT


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Synthetic downloaded sample plus a quick benchmark run on it."""
    root = tmp_path_factory.mktemp("bench")
    data = root / "raw"
    rng = np.random.default_rng(0)
    for category in ("Fibres", "Tips"):
        (data / category).mkdir(parents=True)
        for i in range(2):
            y, x = np.mgrid[0 : INFO_BAR_HEIGHT + 200, 0:240].astype(np.float32)
            img = 0.5 + 0.3 * np.sin(x / (4 + i)) * np.cos(y / 9) + rng.normal(0, 0.02, x.shape)
            img = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(str(data / category / f"{i:03d}_img.png"), img)
    results = root / "results"
    code = denoise_benchmark.main(
        ["--data", str(data), "--out", str(results), "--quick", "--levels", "heavy", "light"]
    )
    assert code == 0
    return data, results


def test_read_summary_parses_types(run):
    _, results = run

    rows = read_summary(results / "denoise_summary.csv")

    baseline = next(r for r in rows if r["method"] == "none")
    nlm = next(r for r in rows if r["method"] == "nlm")
    assert baseline["strength"] is None and baseline["median_ms"] is None
    assert isinstance(nlm["strength"], float) and nlm["median_ms"] > 0
    assert isinstance(nlm["median_psnr"], float)


def test_tuning_curves_cover_every_level_and_method(run):
    _, results = run

    curves = tuning_curves(results / "denoise_quality.csv")

    assert set(curves) == {
        (level, method)
        for level in ("heavy", "light")
        for method in ("gaussian", "median", "bilateral", "nlm")
    }
    strengths = [s for s, _ in curves[("heavy", "nlm")]]
    assert strengths == sorted(strengths) == list(denoise_benchmark.QUICK_GRIDS["nlm"])


def test_most_textured_window_finds_the_detailed_region():
    img = np.full((128, 128), 0.5, dtype=np.float32)
    rng = np.random.default_rng(0)
    img[64:, 64:] = rng.random((64, 64))  # all the detail is in the bottom-right corner

    assert most_textured_window(img, size=64, stride=16) == (64, 64)


def test_most_textured_window_rejects_small_images():
    with pytest.raises(ValueError):
        most_textured_window(np.zeros((32, 32), dtype=np.float32), size=64)


@pytest.mark.parametrize(
    ("method", "strength", "expected"),
    [
        ("nlm", 45.0, "h=45"),
        ("bilateral", 0.15, "σc=0.15"),
        ("median", 5.0, "k=5"),
        ("nlm", None, ""),
    ],
)
def test_format_strength(method, strength, expected):
    assert format_strength(method, strength) == expected


def test_main_writes_light_and_dark_figures(run, tmp_path):
    data, results = run
    out = tmp_path / "figures"

    code = main(
        [
            "--results",
            str(results),
            "--data",
            str(data),
            "--out",
            str(out),
            "--example-level",
            "heavy",
        ]
    )

    assert code == 0
    for stem in ("denoise_quality_vs_speed", "denoise_tuning", "denoise_example"):
        for theme in THEMES:
            image = cv2.imread(str(out / f"{stem}_{theme.name}.png"))
            assert image is not None and image.shape[0] > 100


def test_dark_figure_has_dark_background(run, tmp_path):
    data, results = run
    out = tmp_path / "figures"

    main(["--results", str(results), "--data", str(data), "--out", str(out)])

    light = cv2.imread(str(out / "denoise_tuning_light.png"))
    dark = cv2.imread(str(out / "denoise_tuning_dark.png"))
    assert light[2, 2].mean() > 240
    assert dark[2, 2].mean() < 40


def test_main_fails_without_results(tmp_path, capsys):
    assert main(["--results", str(tmp_path / "missing")]) == 1
    assert "denoise_benchmark" in capsys.readouterr().err


def test_main_skips_example_without_data(run, tmp_path, capsys):
    _, results = run
    out = tmp_path / "figures"

    code = main(["--results", str(results), "--data", str(tmp_path / "nodata"), "--out", str(out)])

    assert code == 0
    assert not (out / "denoise_example_light.png").exists()
    assert (out / "denoise_tuning_light.png").exists()
    assert "skipping the example" in capsys.readouterr().err
