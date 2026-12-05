"""Tests for benchmarks/denoise_benchmark.py on small synthetic images."""

import csv
import json

import cv2
import numpy as np
import pytest

from benchmarks.denoise_benchmark import (
    BASELINE,
    QualityRow,
    Sample,
    SummaryRow,
    load_samples,
    main,
    markdown_table,
    noisy_copy,
    pick_best,
    quality_sweep,
    sorted_summary,
    time_best,
)
from semtool.fetch_data import INFO_BAR_HEIGHT

LEVELS = {"heavy": 10.0, "light": 100.0}
GRIDS = {"gaussian": (1.0, 2.0), "nlm": (20.0,)}


def pattern(seed: int, shape=(64, 80)) -> np.ndarray:
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    img = 0.5 + 0.3 * np.sin(x / (5 + seed)) * np.cos(y / 7)
    return img.astype(np.float32)


@pytest.fixture
def samples() -> list[Sample]:
    return [Sample("Fibres", f"Fibres/{i}.png", pattern(i)) for i in range(3)]


def row(level="heavy", method="gaussian", strength=1.0, psnr=20.0, image="a") -> QualityRow:
    return QualityRow(image, "Fibres", level, 10.0, method, "sigma", strength, psnr, 0.5)


# --- noise ------------------------------------------------------------------


def test_noisy_copy_is_deterministic_per_image_and_level():
    clean = pattern(0)

    same = [noisy_copy(1, 0, clean, 30.0, seed=0) for _ in range(2)]
    other_image = noisy_copy(2, 0, clean, 30.0, seed=0)
    other_level = noisy_copy(1, 1, clean, 30.0, seed=0)
    other_seed = noisy_copy(1, 0, clean, 30.0, seed=1)

    np.testing.assert_array_equal(same[0], same[1])
    for other in (other_image, other_level, other_seed):
        assert not np.array_equal(same[0], other)


# --- quality sweep ----------------------------------------------------------


def test_sweep_scores_every_setting_plus_baseline(samples):
    rows = quality_sweep(samples, LEVELS, GRIDS)

    settings_per_image = 1 + sum(len(g) for g in GRIDS.values())
    assert len(rows) == len(samples) * len(LEVELS) * settings_per_image
    assert {r.method for r in rows} == {BASELINE, *GRIDS}


def test_sweep_is_reproducible(samples):
    assert quality_sweep(samples, LEVELS, GRIDS) == quality_sweep(samples, LEVELS, GRIDS)


def test_sweep_baseline_is_the_noisy_input(samples):
    rows = quality_sweep(samples[:1], {"heavy": 10.0}, GRIDS)
    baseline = next(r for r in rows if r.method == BASELINE)

    noisy = noisy_copy(0, 0, samples[0].image, 10.0, seed=0)
    clean = samples[0].image
    expected = 10 * np.log10(1 / np.mean((clean.astype(np.float64) - noisy) ** 2))
    assert baseline.psnr == pytest.approx(expected)
    assert baseline.strength is None


def test_heavier_noise_scores_lower(samples):
    rows = quality_sweep(samples, LEVELS, GRIDS)
    base = {
        r.noise_level: r.psnr for r in rows if r.method == BASELINE and r.image == samples[0].name
    }

    assert base["heavy"] < base["light"]


def test_sweep_reports_progress(samples):
    messages = []

    quality_sweep(samples, LEVELS, GRIDS, progress=messages.append)

    assert len(messages) == len(samples) * len(LEVELS)


# --- tuning -----------------------------------------------------------------


def test_pick_best_uses_median_psnr_over_images():
    rows = [
        # strength 1: median 20 (one great outlier image does not win it)
        row(strength=1.0, psnr=19.0, image="a"),
        row(strength=1.0, psnr=20.0, image="b"),
        row(strength=1.0, psnr=40.0, image="c"),
        # strength 2: median 25
        row(strength=2.0, psnr=24.0, image="a"),
        row(strength=2.0, psnr=25.0, image="b"),
        row(strength=2.0, psnr=26.0, image="c"),
    ]

    best = pick_best(rows)

    assert best[("heavy", "gaussian")].strength == 2.0
    assert best[("heavy", "gaussian")].median_psnr == 25.0
    assert best[("heavy", "gaussian")].images == 3


def test_pick_best_tunes_each_noise_level_separately():
    rows = [
        row(level="heavy", strength=1.0, psnr=10.0),
        row(level="heavy", strength=2.0, psnr=12.0),
        row(level="light", strength=1.0, psnr=30.0),
        row(level="light", strength=2.0, psnr=28.0),
    ]

    best = pick_best(rows)

    assert best[("heavy", "gaussian")].strength == 2.0
    assert best[("light", "gaussian")].strength == 1.0


def test_time_best_times_methods_but_not_baseline(samples):
    best = pick_best(quality_sweep(samples, {"heavy": 10.0}, GRIDS))

    timed = time_best(samples[:1], best, {"heavy": 10.0}, repeat=1)

    assert timed[("heavy", BASELINE)].median_ms is None
    for method in GRIDS:
        ms = timed[("heavy", method)].median_ms
        assert ms is not None and ms > 0
        assert timed[("heavy", method)].strength == best[("heavy", method)].strength


# --- reporting --------------------------------------------------------------


def summary_row(level, method, psnr, strength=1.0, ms=1.0) -> SummaryRow:
    parameter = "" if method == BASELINE else "h"
    return SummaryRow(level, method, parameter, strength, psnr, 0.5, ms, 3)


def test_sorted_summary_orders_levels_then_baseline_then_psnr():
    summary = {
        ("light", "nlm"): summary_row("light", "nlm", 35),
        ("heavy", "nlm"): summary_row("heavy", "nlm", 25),
        ("heavy", "gaussian"): summary_row("heavy", "gaussian", 22),
        ("heavy", BASELINE): summary_row("heavy", BASELINE, 12, None, None),
    }

    ordered = sorted_summary(summary, ["heavy", "light"])

    assert [(r.noise_level, r.method) for r in ordered] == [
        ("heavy", BASELINE),
        ("heavy", "gaussian"),
        ("heavy", "nlm"),
        ("light", "nlm"),
    ]


def test_markdown_table_formats_rows():
    rows = [
        summary_row("heavy", BASELINE, 12.345, None, None),
        summary_row("heavy", "nlm", 25.0, strength=30.0, ms=412.34),
    ]

    lines = markdown_table(rows).splitlines()

    assert lines[0].startswith("| Noise | Method")
    assert lines[2] == "| heavy | none | - | 12.35 | 0.500 | - |"
    assert lines[3] == "| heavy | nlm | h=30 | 25.00 | 0.500 | 412.3 |"


# --- end to end -------------------------------------------------------------


@pytest.fixture
def data_root(tmp_path):
    """Fake downloaded sample: 2 categories x 2 images, tall enough for the info-bar crop."""
    root = tmp_path / "raw"
    for category in ("Fibres", "Tips"):
        folder = root / category
        folder.mkdir(parents=True)
        for i in range(2):
            img = pattern(i, shape=(INFO_BAR_HEIGHT + 64, 96))
            cv2.imwrite(str(folder / f"{i:03d}_img.png"), np.round(img * 255).astype(np.uint8))
    return root


def test_load_samples_crops_info_bar(data_root):
    samples = load_samples(data_root)

    assert len(samples) == 4
    assert all(s.image.shape == (64, 96) for s in samples)
    assert len(load_samples(data_root, per_category=1)) == 2


def test_main_quick_run_writes_all_outputs(data_root, tmp_path, capsys):
    out = tmp_path / "results"

    code = main(["--data", str(data_root), "--out", str(out), "--quick", "--levels", "medium"])

    assert code == 0
    with (out / "denoise_summary.csv").open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    assert {r["method"] for r in summary} == {BASELINE, "gaussian", "median", "bilateral", "nlm"}
    assert (out / "denoise_quality.csv").is_file()
    env = json.loads((out / "denoise_env.json").read_text(encoding="utf-8"))
    assert env["opencv_threads"] >= 1
    assert env["images"] == 2  # --quick: one image per category
    assert "| medium | none |" in capsys.readouterr().out


def test_main_fails_without_data(tmp_path, capsys):
    code = main(["--data", str(tmp_path / "missing"), "--out", str(tmp_path / "out"), "--quick"])

    assert code == 1
    assert "fetch_data" in capsys.readouterr().err
