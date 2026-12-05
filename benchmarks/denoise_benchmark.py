"""Denoising benchmark: image quality vs runtime of the OpenCV filters in semtool.denoise.

For every image in the NFFA sample (info bar cropped) and every noise level, a noisy
copy is made with semtool.simulate.add_noise and denoised by each method at every
strength in its parameter grid. Each method is then tuned per noise level (the strength
with the best median PSNR across images) and only the tuned settings are timed.

Outputs, in --out (default results/):
    denoise_quality.csv   one row per image x noise level x method x strength
    denoise_summary.csv   tuned strength, median PSNR/SSIM and runtime per level x method
    denoise_env.json      versions, OpenCV thread count and settings, for reproducibility
and a Markdown results table on stdout.

Usage::

    python -m benchmarks.denoise_benchmark            # full run, 10-15 minutes
    python -m benchmarks.denoise_benchmark --quick    # smoke test, about 1.5 minutes

Caveats worth stating with the results: the parameters are tuned and evaluated on the
same images (no train/test split), and the "clean" references are JPEGs that carry
their own noise and compression artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import skimage

from semtool import __version__
from semtool.denoise import STRENGTH_PARAMETER, denoise
from semtool.fetch_data import CATEGORIES, INFO_BAR_HEIGHT, existing_images
from semtool.io import crop_info_bar, load_image
from semtool.metrics import psnr, ssim
from semtool.simulate import add_noise
from semtool.timing import time_call

# Electrons per pixel at brightness 1.0: fewer electrons = shorter dwell time = more noise.
NOISE_LEVELS: dict[str, float] = {"heavy": 10.0, "medium": 30.0, "light": 100.0}
READ_SIGMA = 0.01

# Strength grids per method (see semtool.denoise for units). They span the noise levels:
# at brightness 0.5 the noise std is about 57 (heavy), 33 (medium) and 18 (light) grey
# levels, and NLM's h works best near that value.
GRIDS: dict[str, tuple[float, ...]] = {
    "gaussian": (0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    "median": (3, 5, 7, 9),
    "bilateral": (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0),
    "nlm": (10.0, 20.0, 30.0, 45.0, 60.0),
}
QUICK_GRIDS: dict[str, tuple[float, ...]] = {
    "gaussian": (1.0, 2.0),
    "median": (3, 5),
    "bilateral": (0.1, 0.3),
    "nlm": (20.0, 40.0),
}

BASELINE = "none"  # the noisy input itself, scored like a method


@dataclass(frozen=True)
class Sample:
    category: str
    name: str
    image: np.ndarray


@dataclass(frozen=True)
class QualityRow:
    image: str
    category: str
    noise_level: str
    peak: float
    method: str
    parameter: str
    strength: float | None
    psnr: float
    ssim: float


@dataclass(frozen=True)
class SummaryRow:
    noise_level: str
    method: str
    parameter: str
    strength: float | None
    median_psnr: float
    median_ssim: float
    median_ms: float | None
    images: int


def load_samples(root: Path, per_category: int | None = None) -> list[Sample]:
    """Load downloaded images from ``root/<category>/``, cropped to remove the info bar."""
    samples = []
    for category in CATEGORIES:
        paths = existing_images(root / category)[:per_category]
        for path in paths:
            image = crop_info_bar(load_image(path), INFO_BAR_HEIGHT)
            samples.append(Sample(category=category, name=f"{category}/{path.name}", image=image))
    return samples


def noisy_copy(sample_index: int, level_index: int, clean: np.ndarray, peak: float, seed: int):
    """Deterministic noisy version: every method sees exactly the same noise."""
    rng = np.random.default_rng([seed, sample_index, level_index])
    return add_noise(clean, peak=peak, read_sigma=READ_SIGMA, rng=rng)


def quality_sweep(
    samples: Sequence[Sample],
    levels: dict[str, float],
    grids: dict[str, Sequence[float]],
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> list[QualityRow]:
    """Score every method x strength on every sample and noise level."""
    rows = []
    for li, (level, peak) in enumerate(levels.items()):
        for si, sample in enumerate(samples):
            noisy = noisy_copy(si, li, sample.image, peak, seed)
            settings: list[tuple[str, float | None]] = [(BASELINE, None)]
            settings += [(m, s) for m, grid in grids.items() for s in grid]
            for method, strength in settings:
                out = noisy if method == BASELINE else denoise(noisy, method, strength)
                rows.append(
                    QualityRow(
                        image=sample.name,
                        category=sample.category,
                        noise_level=level,
                        peak=peak,
                        method=method,
                        parameter=STRENGTH_PARAMETER.get(method, ""),
                        strength=strength,
                        psnr=psnr(sample.image, out),
                        ssim=ssim(sample.image, out),
                    )
                )
            if progress:
                progress(f"{level:6s} {si + 1:3d}/{len(samples)}  {sample.name}")
    return rows


def pick_best(rows: Iterable[QualityRow]) -> dict[tuple[str, str], SummaryRow]:
    """For each noise level and method, the strength with the highest median PSNR."""
    groups: dict[tuple[str, str, float | None], list[QualityRow]] = defaultdict(list)
    for r in rows:
        groups[(r.noise_level, r.method, r.strength)].append(r)

    best: dict[tuple[str, str], SummaryRow] = {}
    for (level, method, strength), group in groups.items():
        candidate = SummaryRow(
            noise_level=level,
            method=method,
            parameter=group[0].parameter,
            strength=strength,
            median_psnr=statistics.median(r.psnr for r in group),
            median_ssim=statistics.median(r.ssim for r in group),
            median_ms=None,
            images=len(group),
        )
        current = best.get((level, method))
        if current is None or candidate.median_psnr > current.median_psnr:
            best[(level, method)] = candidate
    return best


def time_best(
    samples: Sequence[Sample],
    best: dict[tuple[str, str], SummaryRow],
    levels: dict[str, float],
    seed: int = 0,
    repeat: int = 7,
) -> dict[tuple[str, str], SummaryRow]:
    """Time each tuned setting on ``samples``.

    Runtime is the median over samples of each sample's median over ``repeat`` runs.
    """
    level_index = {level: i for i, level in enumerate(levels)}
    timed = {}
    for key, row in best.items():
        if row.method == BASELINE:
            timed[key] = row
            continue
        per_sample = []
        for si, sample in enumerate(samples):
            noisy = noisy_copy(
                si, level_index[row.noise_level], sample.image, levels[row.noise_level], seed
            )
            _, t = time_call(denoise, noisy, row.method, row.strength, repeat=repeat)
            per_sample.append(t.median_s)
        timed[key] = SummaryRow(**{**asdict(row), "median_ms": 1e3 * statistics.median(per_sample)})
    return timed


def sorted_summary(
    summary: dict[tuple[str, str], SummaryRow], levels: Iterable[str]
) -> list[SummaryRow]:
    """Rows ordered by noise level, then baseline first and methods by PSNR, best last."""
    order = list(levels)
    return sorted(
        summary.values(),
        key=lambda r: (order.index(r.noise_level), r.method != BASELINE, r.median_psnr),
    )


def format_strength(row: SummaryRow) -> str:
    if row.strength is None:
        return "-"
    value = int(row.strength) if float(row.strength).is_integer() else row.strength
    return f"{row.parameter}={value}"


def markdown_table(rows: Sequence[SummaryRow]) -> str:
    lines = [
        "| Noise | Method | Tuned parameter | PSNR (dB) | SSIM | Time (ms) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        ms = "-" if r.median_ms is None else f"{r.median_ms:.1f}"
        lines.append(
            f"| {r.noise_level} | {r.method} | {format_strength(r)} "
            f"| {r.median_psnr:.2f} | {r.median_ssim:.3f} | {ms} |"
        )
    return "\n".join(lines)


def write_csv(rows: Sequence, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)


def environment(args: argparse.Namespace, n_images: int, n_timed: int, grids: dict) -> dict:
    return {
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "semtool": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "numpy": np.__version__,
        "scikit_image": skimage.__version__,
        "images": n_images,
        "timed_images": n_timed,
        "timing_repeat": args.repeat,
        "seed": args.seed,
        "noise_levels": {k: v for k, v in NOISE_LEVELS.items() if k in args.levels},
        "read_sigma": READ_SIGMA,
        "info_bar_height": INFO_BAR_HEIGHT,
        "grids": grids,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="downloaded sample")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    parser.add_argument(
        "--per-category",
        type=int,
        default=None,
        metavar="N",
        help="use at most N images per category (default: all)",
    )
    parser.add_argument(
        "--levels", nargs="+", choices=list(NOISE_LEVELS), default=list(NOISE_LEVELS)
    )
    parser.add_argument("--methods", nargs="+", choices=list(GRIDS), default=list(GRIDS))
    parser.add_argument(
        "--timing-images",
        type=int,
        default=3,
        metavar="N",
        help="images used for timing (runtime barely depends on content)",
    )
    parser.add_argument("--repeat", type=int, default=7, help="timed runs per measurement")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--quick", action="store_true", help="small grids, 1 image per category, 3 timing repeats"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.per_category = 1
        args.repeat = 3
    grids = {m: (QUICK_GRIDS if args.quick else GRIDS)[m] for m in args.methods}
    levels = {k: NOISE_LEVELS[k] for k in args.levels}

    samples = load_samples(args.data, args.per_category)
    if not samples:
        print(f"No images in {args.data}; run: python -m semtool.fetch_data", file=sys.stderr)
        return 1
    print(
        f"{len(samples)} images, levels {list(levels)}, methods {list(grids)}, "
        f"OpenCV {cv2.__version__} with {cv2.getNumThreads()} threads"
    )

    start = time.perf_counter()
    rows = quality_sweep(samples, levels, grids, args.seed, progress=print)
    timed_samples = samples[:: max(1, len(samples) // args.timing_images)][: args.timing_images]
    summary = time_best(timed_samples, pick_best(rows), levels, args.seed, args.repeat)
    ordered = sorted_summary(summary, levels)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "denoise_quality.csv")
    write_csv(ordered, args.out / "denoise_summary.csv")
    env = environment(args, len(samples), len(timed_samples), grids)
    (args.out / "denoise_env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    print(f"\nDone in {time.perf_counter() - start:.0f} s. Results in {args.out}/\n")
    print(markdown_table(ordered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
