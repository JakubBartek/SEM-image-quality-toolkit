"""Command-line interface for semtool.

Each processing module registers its own subcommand here as it is implemented
(e.g. ``semtool denoise input.tif --method nlm``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from semtool import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semtool",
        description="Image-quality toolkit for SEM images.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    # Unreachable until the first subcommand is registered.
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
