"""Figures for the README from the denoising benchmark results.

Reads results/denoise_summary.csv and results/denoise_quality.csv (written by
benchmarks/denoise_benchmark.py) and writes to docs/figures/, each in a light and a
dark variant for GitHub's two themes:

    denoise_quality_vs_speed_{light,dark}.png   tuned methods: PSNR vs runtime
    denoise_tuning_{light,dark}.png             PSNR vs strength, per method
    denoise_example_{light,dark}.png            zoomed crop: clean, noisy, each filter

Usage::

    pip install -e ".[analysis]"
    python -m benchmarks.denoise_figures
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # file output only; no GUI backend needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from benchmarks.denoise_benchmark import BASELINE, NOISE_LEVELS, load_samples, noisy_copy  # noqa: E402
from semtool.denoise import denoise  # noqa: E402
from semtool.metrics import psnr  # noqa: E402

METHOD_ORDER = ("gaussian", "median", "bilateral", "nlm")
METHOD_LABEL = {"gaussian": "Gaussian", "median": "Median", "bilateral": "Bilateral", "nlm": "NLM"}
# Identity is carried by marker shape and a direct label, not by colour: four
# categorical hues cannot all stay distinguishable in a scatter for colour-blind readers.
METHOD_MARKER = {"gaussian": "o", "median": "s", "bilateral": "^", "nlm": "D"}
LEVEL_LABEL = {"heavy": "Heavy noise", "medium": "Medium noise", "light": "Light noise"}


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink_secondary: str
    grid: str
    axis: str
    series: str
    # Ordinal ramp for noise levels, light -> heavy (one hue, darker = more noise).
    levels: dict[str, str]


THEMES = (
    Theme(
        name="light",
        surface="#ffffff",
        ink="#191919",
        ink_secondary="#666666",
        grid="#e7e7e7",
        axis="#c2c2c2",
        series="#257de0",
        levels={"light": "#84b9f3", "medium": "#257de0", "heavy": "#0f4a96"},
    ),
    Theme(
        name="dark",
        surface="#191919",
        ink="#efefef",
        ink_secondary="#9c9c9c",
        grid="#303030",
        axis="#474747",
        series="#338ced",
        levels={"light": "#1757ac", "medium": "#338ced", "heavy": "#9dc8f7"},
    ),
)


# --- reading results --------------------------------------------------------


def _strength(value: str) -> float | None:
    return None if value in ("", "None") else float(value)


def read_summary(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["strength"] = _strength(r["strength"])
        r["median_psnr"] = float(r["median_psnr"])
        r["median_ssim"] = float(r["median_ssim"])
        r["median_ms"] = None if r["median_ms"] in ("", "None") else float(r["median_ms"])
    return rows


def tuning_curves(quality_path: Path) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """Median PSNR over images for each (noise level, method) at every strength."""
    groups: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    with quality_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] != BASELINE:
                groups[(r["noise_level"], r["method"], float(r["strength"]))].append(
                    float(r["psnr"])
                )
    curves: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for (level, method, strength), values in sorted(groups.items()):
        curves[(level, method)].append((strength, statistics.median(values)))
    return dict(curves)


def ordered_levels(rows: Sequence[dict]) -> list[str]:
    present = {r["noise_level"] for r in rows}
    return [level for level in NOISE_LEVELS if level in present]


def format_strength(method: str, strength: float | None) -> str:
    if strength is None:
        return ""
    name = {"gaussian": "σ", "median": "k", "bilateral": "σc", "nlm": "h"}[method]
    value = int(strength) if float(strength).is_integer() else strength
    return f"{name}={value}"


# --- styling ----------------------------------------------------------------


def apply_theme(fig: Figure, theme: Theme) -> None:
    fig.patch.set_facecolor(theme.surface)
    for ax in fig.axes:
        ax.set_facecolor(theme.surface)
        ax.tick_params(colors=theme.ink_secondary, labelsize=9, length=0)
        ax.xaxis.label.set_color(theme.ink_secondary)
        ax.yaxis.label.set_color(theme.ink_secondary)
        ax.title.set_color(theme.ink)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(theme.axis)
        ax.grid(True, axis="y", color=theme.grid, linewidth=0.8)
        ax.set_axisbelow(True)


def _ui_font() -> str:
    """First installed system sans from the preferred list (avoids missing-font warnings)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Segoe UI", "Helvetica", "Arial"):
        if family in installed:
            return family
    return "DejaVu Sans"  # bundled with matplotlib


def new_figure(width: float, height: float, ncols: int, **kwargs) -> tuple[Figure, np.ndarray]:
    plt.rcParams["font.family"] = _ui_font()
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), squeeze=False, **kwargs)
    return fig, axes[0]


# --- figures ----------------------------------------------------------------


# Label positions tried around a point, in offset points: (dx, dy, ha, va).
_LABEL_CANDIDATES = (
    (9, 2, "left", "bottom"),
    (9, -2, "left", "top"),
    (-9, 2, "right", "bottom"),
    (-9, -2, "right", "top"),
    (0, 9, "center", "bottom"),
    (0, -9, "center", "top"),
    (12, 12, "left", "bottom"),
    (12, -12, "left", "top"),
    (-12, 12, "right", "bottom"),
    (-12, -12, "right", "top"),
)


def place_labels(ax, items: Sequence[tuple[float, float, str]], avoid: list, theme: Theme) -> None:
    """Direct-label points without overlapping each other, the markers or ``avoid`` boxes.

    Greedy: each label takes the first candidate position whose box stays inside the
    axes and overlaps nothing placed so far. Call after the layout is final.
    """
    renderer = ax.figure.canvas.get_renderer()
    inside = ax.get_window_extent(renderer)
    occupied = list(avoid)
    for x, y in [(x, y) for x, y, _ in items]:
        px, py = ax.transData.transform((x, y))
        occupied.append(Bbox.from_extents(px - 7, py - 7, px + 7, py + 7))
    for x, y, text in sorted(items):
        chosen = None
        for dx, dy, ha, va in _LABEL_CANDIDATES:
            ann = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.5,
                color=theme.ink,
            )
            box = ann.get_window_extent(renderer).expanded(1.04, 1.2)
            fits = (
                box.x0 >= inside.x0
                and box.x1 <= inside.x1
                and box.y0 >= inside.y0
                and box.y1 <= inside.y1
            )
            if fits and not any(box.overlaps(o) for o in occupied):
                chosen = box
                break
            ann.remove()
        if chosen is None:  # nothing fits cleanly: fall back to the first position
            dx, dy, ha, va = _LABEL_CANDIDATES[0]
            ann = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.5,
                color=theme.ink,
            )
            chosen = ann.get_window_extent(renderer)
        occupied.append(chosen)


def quality_vs_speed(summary: Sequence[dict], theme: Theme) -> Figure:
    levels = ordered_levels(summary)
    fig, axes = new_figure(4.2 * len(levels), 4.4, len(levels))
    labels: list[tuple] = []  # placed after the layout is final
    for ax, level in zip(axes, levels, strict=True):
        rows = {r["method"]: r for r in summary if r["noise_level"] == level}
        points = [rows[m] for m in METHOD_ORDER if m in rows]
        base = rows.get(BASELINE)
        baseline_text = None
        if base:
            ax.axhline(base["median_psnr"], color=theme.ink_secondary, linewidth=1, linestyle="--")
            baseline_text = ax.annotate(
                f"noisy input {base['median_psnr']:.1f} dB",
                (0.02, base["median_psnr"]),
                xycoords=("axes fraction", "data"),
                xytext=(0, 4),
                textcoords="offset points",
                fontsize=8,
                color=theme.ink_secondary,
            )
        for r in points:
            ax.plot(
                r["median_ms"],
                r["median_psnr"],
                marker=METHOD_MARKER[r["method"]],
                markersize=9,
                color=theme.series,
                markeredgecolor=theme.surface,
                markeredgewidth=1.5,
                linestyle="none",
            )
        ax.set_xscale("log")
        ms = [r["median_ms"] for r in points]
        ax.set_xlim(min(ms) / 3, max(ms) * 8)  # room for labels on both sides
        psnrs = [r["median_psnr"] for r in points] + ([base["median_psnr"]] if base else [])
        ax.set_ylim(min(psnrs) - 1.5, max(psnrs) + 1.5)
        ax.set_title(f"{LEVEL_LABEL[level]}: {NOISE_LEVELS[level]:g} electrons/pixel", fontsize=10)
        ax.set_xlabel("Runtime per image (ms, log scale)", fontsize=9)
        items = [
            (
                r["median_ms"],
                r["median_psnr"],
                f"{METHOD_LABEL[r['method']]} ({format_strength(r['method'], r['strength'])})",
            )
            for r in points
        ]
        labels.append((ax, items, baseline_text))
    axes[0].set_ylabel("Median PSNR (dB), higher is better", fontsize=9)
    handles = [
        plt.Line2D(
            [],
            [],
            marker=METHOD_MARKER[m],
            color=theme.series,
            linestyle="none",
            markersize=7,
            label=METHOD_LABEL[m],
        )
        for m in METHOD_ORDER
    ]
    apply_theme(fig, theme)
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9,
        labelcolor=theme.ink_secondary,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    renderer = fig.canvas.get_renderer()
    for ax, items, baseline_text in labels:
        avoid = [baseline_text.get_window_extent(renderer)] if baseline_text else []
        place_labels(ax, items, avoid, theme)
    return fig


def tuning(curves: dict, summary: Sequence[dict], theme: Theme) -> Figure:
    levels = ordered_levels(summary)
    methods = [m for m in METHOD_ORDER if any(k[1] == m for k in curves)]
    units = {
        "gaussian": "σ (px)",
        "median": "kernel size (px)",
        "bilateral": "σ colour (intensity)",
        "nlm": "h (grey levels)",
    }
    best = {(r["noise_level"], r["method"]): r for r in summary}
    fig, axes = new_figure(3.3 * len(methods), 3.6, len(methods), sharey=True)
    for ax, method in zip(axes, methods, strict=True):
        for level in levels:
            points = curves.get((level, method), [])
            if not points:
                continue
            xs, ys = zip(*points, strict=True)
            color = theme.levels[level]
            ax.plot(
                xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=LEVEL_LABEL[level]
            )
            b = best.get((level, method))
            if b:
                ax.plot(
                    b["strength"],
                    b["median_psnr"],
                    marker="o",
                    markersize=10,
                    markerfacecolor="none",
                    markeredgecolor=theme.ink,
                    markeredgewidth=1.2,
                )
        ax.set_title(METHOD_LABEL[method], fontsize=10)
        ax.set_xlabel(units[method], fontsize=9)
    axes[0].set_ylabel("Median PSNR (dB)", fontsize=9)
    handles = [
        plt.Line2D([], [], color=theme.levels[lv], linewidth=2, label=LEVEL_LABEL[lv])
        for lv in levels
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            markersize=9,
            markerfacecolor="none",
            markeredgecolor=theme.ink,
            linestyle="none",
            label="tuned value",
        )
    )
    apply_theme(fig, theme)
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        labelcolor=theme.ink_secondary,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def most_textured_window(img: np.ndarray, size: int, stride: int = 16) -> tuple[int, int]:
    """Top-left corner of the ``size`` x ``size`` window with the most edge detail."""
    if img.shape[0] < size or img.shape[1] < size:
        raise ValueError(f"Image {img.shape} is smaller than the {size}px window")
    energy = np.abs(cv2.Laplacian(img.astype(np.float32), cv2.CV_32F))
    best, best_score = (0, 0), -1.0
    for y in range(0, img.shape[0] - size + 1, stride):
        for x in range(0, img.shape[1] - size + 1, stride):
            score = float(energy[y : y + size, x : x + size].mean())
            if score > best_score:
                best, best_score = (y, x), score
    return best


def example_panel(
    clean: np.ndarray,
    noisy: np.ndarray,
    level: str,
    summary: Sequence[dict],
    theme: Theme,
    crop: int = 160,
) -> Figure:
    tuned = {r["method"]: r for r in summary if r["noise_level"] == level}
    y, x = most_textured_window(clean, crop)
    window = (slice(y, y + crop), slice(x, x + crop))
    tiles = [
        ("Clean reference", clean, None),
        (f"Noisy ({LEVEL_LABEL[level].lower()})", noisy, psnr(clean, noisy)),
    ]
    for method in METHOD_ORDER:
        if method in tuned:
            r = tuned[method]
            out = denoise(noisy, method, r["strength"])
            title = f"{METHOD_LABEL[method]} ({format_strength(method, r['strength'])})"
            tiles.append((title, out, psnr(clean, out)))

    fig, axes = new_figure(2.3 * len(tiles), 2.75, len(tiles))
    for ax, (title, img, score) in zip(axes, tiles, strict=True):
        ax.imshow(img[window], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9, color=theme.ink)
        caption = "" if score is None else f"{score:.1f} dB (full image)"
        ax.set_xlabel(caption, fontsize=8.5, color=theme.ink_secondary)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.patch.set_facecolor(theme.surface)
    fig.tight_layout()
    return fig


# --- main -------------------------------------------------------------------


def save(fig: Figure, out_dir: Path, stem: str, theme: Theme) -> Path:
    path = out_dir / f"{stem}_{theme.name}.png"
    fig.savefig(path, dpi=150, facecolor=theme.surface)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument(
        "--example-level",
        choices=list(NOISE_LEVELS),
        default="medium",
        help="noise level shown in the example panel",
    )
    parser.add_argument(
        "--example-image",
        default=None,
        metavar="CATEGORY/FILE",
        help="image for the example panel (default: the first one)",
    )
    parser.add_argument("--seed", type=int, default=0, help="must match the benchmark's seed")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary_path = args.results / "denoise_summary.csv"
    quality_path = args.results / "denoise_quality.csv"
    if not summary_path.is_file() or not quality_path.is_file():
        print(
            f"No results in {args.results}; run python -m benchmarks.denoise_benchmark first",
            file=sys.stderr,
        )
        return 1

    summary = read_summary(summary_path)
    curves = tuning_curves(quality_path)
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for theme in THEMES:
        written.append(
            save(quality_vs_speed(summary, theme), args.out, "denoise_quality_vs_speed", theme)
        )
        written.append(save(tuning(curves, summary, theme), args.out, "denoise_tuning", theme))

    samples = load_samples(args.data)
    if not samples:
        print(f"No images in {args.data}; skipping the example panel", file=sys.stderr)
    else:
        names = [s.name for s in samples]
        index = names.index(args.example_image) if args.example_image else 0
        level_index = list(NOISE_LEVELS).index(args.example_level)
        clean = samples[index].image
        # Same seed and indices as the benchmark, so this is the exact noisy image it scored.
        noisy = noisy_copy(index, level_index, clean, NOISE_LEVELS[args.example_level], args.seed)
        for theme in THEMES:
            fig = example_panel(clean, noisy, args.example_level, summary, theme)
            written.append(save(fig, args.out, "denoise_example", theme))

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
