"""Command-line interface for semtool.

Each processing module registers its own subcommand here, e.g.::

    semtool denoise input.tif --method nlm
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from semtool import __version__
from semtool.denoise import METHODS, NOISE_LEVELS, STRENGTH_PARAMETER, TUNED_STRENGTH, denoise
from semtool.io import crop_info_bar, load_image, save_image

_JPEG_SUFFIXES = {".jpg", ".jpeg"}


def _add_denoise_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "denoise",
        help="denoise an image",
        description=(
            "Denoise an SEM image with one of four OpenCV filters. Without --strength, the "
            "strength tuned for --noise-level in the project's benchmark is used."
        ),
        epilog=(
            "strength units: gaussian sigma (px), median kernel size (odd px), bilateral "
            "sigma_color (intensity, 0-1), nlm h (grey levels, 0-255)"
        ),
    )
    p.add_argument("input", type=Path, help="input image (8- or 16-bit, any OpenCV format)")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output image; format follows the suffix (default: <input>_<method>.png)",
    )
    p.add_argument(
        "-m",
        "--method",
        choices=sorted(METHODS),
        default="gaussian",
        help="filter (default: %(default)s, the best quality per millisecond in the benchmark)",
    )
    p.add_argument("-s", "--strength", type=float, help="filter strength; overrides --noise-level")
    p.add_argument(
        "-n",
        "--noise-level",
        choices=NOISE_LEVELS,
        default="medium",
        help="use the strength tuned for this noise level (default: %(default)s)",
    )
    p.add_argument(
        "--crop-rows",
        type=int,
        default=0,
        metavar="N",
        help="remove N rows from the bottom first, e.g. the info bar (178 for NFFA images)",
    )
    p.add_argument(
        "--bit-depth",
        type=int,
        choices=(8, 16),
        help="output bit depth (default: 8 for JPEG, 16 otherwise)",
    )
    p.add_argument("-f", "--force", action="store_true", help="overwrite an existing output")
    p.set_defaults(handler=_run_denoise)


def _run_denoise(args: argparse.Namespace) -> int:
    output = args.output or args.input.with_name(f"{args.input.stem}_{args.method}.png")
    if output.resolve() == args.input.resolve():
        raise ValueError("output would overwrite the input image")
    if output.exists() and not args.force:
        raise FileExistsError(f"{output} already exists (use --force to overwrite)")

    is_jpeg = output.suffix.lower() in _JPEG_SUFFIXES
    bit_depth = args.bit_depth or (8 if is_jpeg else 16)
    if is_jpeg and bit_depth != 8:
        raise ValueError("JPEG only supports 8-bit output; use .png or .tif for 16-bit")

    strength = args.strength
    if strength is None:
        strength = TUNED_STRENGTH[args.noise_level][args.method]

    img = load_image(args.input)
    if args.crop_rows:
        img = crop_info_bar(img, args.crop_rows)

    start = time.perf_counter()
    result = denoise(img, args.method, strength)
    elapsed_ms = (time.perf_counter() - start) * 1e3

    save_image(output, result, bit_depth=bit_depth)
    value = int(strength) if float(strength).is_integer() else strength
    print(
        f"{args.input} -> {output}  "
        f"({args.method}, {STRENGTH_PARAMETER[args.method]}={value}, {elapsed_ms:.0f} ms)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semtool",
        description="Image-quality toolkit for SEM images.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    _add_denoise_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        return args.handler(args)
    except (OSError, ValueError, TypeError) as exc:
        # Expected failures (missing file, bad strength, unwritable output) get a short
        # message instead of a traceback.
        print(f"semtool: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
