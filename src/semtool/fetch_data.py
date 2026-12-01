"""Download a small, reproducible sample of the NFFA-EUROPE SEM dataset.

The dataset (Aversa et al., Scientific Data 5, 180172, 2018; CC BY 4.0) is only
distributed as one tar archive per category, 12.1 GB in total. Instead of downloading
whole archives, each one is read as a stream: the first N images are written to disk
and the connection is closed. A tar archive's member order never changes, so the same
N images are fetched on every run.

Usage::

    python -m semtool.fetch_data                       # 5 images from each category
    python -m semtool.fetch_data --per-category 10 --categories Fibres Tips
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import tarfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.error import URLError
from urllib.request import Request, urlopen

RECORD_ID = "qtq9v-ys023"
RECORD_URL = f"https://b2share.eudat.eu/records/{RECORD_ID}"

CATEGORIES: tuple[str, ...] = (
    "Biological",
    "Fibres",
    "Films_Coated_Surface",
    "MEMS_devices_and_electrodes",
    "Nanowires",
    "Particles",
    "Patterned_surface",
    "Porous_Sponge",
    "Powder",
    "Tips",
)

IMAGE_SUFFIXES = frozenset({".tif", ".tiff", ".jpg", ".jpeg", ".png"})

# Guard against a malformed or unexpected archive member filling the disk.
MAX_IMAGE_BYTES = 64 * 2**20

# Rows to be removed
INFO_BAR_HEIGHT = 178

DEFAULT_OUT = Path("data/raw")
DEFAULT_EXPECTED = Path(__file__).with_name("nffa_sample.sha256")

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")


@dataclass(frozen=True)
class ImageRecord:
    """One downloaded image: its path relative to the output root, hash and size."""

    path: str
    sha256: str
    size: int


def category_url(category: str) -> str:
    """Direct download URL of one category's tar archive."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category {category!r}; expected one of {CATEGORIES}")
    return f"{RECORD_URL}/files/{category}.tar?download=1"


def is_image_name(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES


def safe_file_name(member_name: str) -> str:
    """Reduce an archive member name to a harmless file name.

    Only the last path component is kept (so ``../../x.png`` and ``/abs/x.png`` cannot
    escape the output folder) and unusual characters are replaced.
    """
    base = member_name.replace("\\", "/").rsplit("/", 1)[-1]
    return _UNSAFE_CHARS.sub("_", base) or "image"


def existing_images(folder: Path) -> list[Path]:
    """Images already downloaded into ``folder``, in download order."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and is_image_name(p.name))


def extract_images(stream: BinaryIO, out_dir: Path, limit: int) -> list[Path]:
    """Read a tar archive sequentially from ``stream`` and save its first ``limit`` images.

    ``stream`` does not need to be seekable (an HTTP response works). Reading stops as
    soon as ``limit`` images are saved, so the rest of the archive is never downloaded.
    Files are named ``000_<name>``, ``001_<name>``, ... in archive order. Each file is
    written to a ``.part`` file first and renamed when complete, so an interrupted run
    never leaves a truncated image that looks finished.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with tarfile.open(fileobj=stream, mode="r|*") as tar:
        for member in tar:
            if not member.isfile() or not is_image_name(member.name):
                continue
            if member.size > MAX_IMAGE_BYTES:
                continue

            source = tar.extractfile(member)
            if source is None:
                continue

            target = out_dir / f"{len(written):03d}_{safe_file_name(member.name)}"
            partial = target.with_name(target.name + ".part")
            with source, partial.open("wb") as f:
                while chunk := source.read(2**20):
                    f.write(chunk)
            partial.replace(target)
            written.append(target)

            if len(written) >= limit:
                break

    return written


def fetch_category(
    category: str,
    out_root: Path,
    limit: int,
    *,
    timeout: float = 60.0,
    open_url: Callable[..., BinaryIO] | None = None,
) -> list[Path]:
    """Ensure ``out_root/category`` holds at least ``limit`` images; download if not.

    ``open_url`` defaults to :func:`urllib.request.urlopen`; tests pass a fake.
    """
    open_url = open_url or urlopen
    out_dir = out_root / category
    have = existing_images(out_dir)
    if len(have) >= limit:
        return have[:limit]

    request = Request(category_url(category), headers={"User-Agent": "semtool-fetch-data"})
    with open_url(request, timeout=timeout) as response:
        return extract_images(response, out_dir, limit)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(2**20):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(out_root: Path, categories: Iterable[str] = CATEGORIES) -> list[ImageRecord]:
    """Hash every downloaded image under ``out_root`` for the given categories."""
    records = []
    for category in categories:
        for path in existing_images(out_root / category):
            records.append(
                ImageRecord(
                    path=path.relative_to(out_root).as_posix(),
                    sha256=sha256_of(path),
                    size=path.stat().st_size,
                )
            )
    return records


def write_manifest(records: Iterable[ImageRecord], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "sha256", "size"])
        for r in records:
            writer.writerow([r.path, r.sha256, r.size])


def read_expected(path: Path) -> dict[str, str]:
    """Parse a ``sha256sum``-style file: ``<hash>  <relative/path>`` per line."""
    expected = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            digest, rel = line.split(maxsplit=1)
            expected[rel.strip()] = digest.lower()
    return expected


def write_expected(records: Iterable[ImageRecord], path: Path) -> None:
    lines = [f"{r.sha256}  {r.path}" for r in sorted(records, key=lambda r: r.path)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(records: Iterable[ImageRecord], expected: dict[str, str]) -> list[str]:
    """Compare downloaded images with the expected hashes.

    Only images that were downloaded are checked: fetching fewer categories or fewer
    images per category than the expected file lists is not an error. Fetching more
    is, because the extra images are unverified (rerun with ``--update-expected``).
    """
    problems = []
    for r in records:
        want = expected.get(r.path)
        if want is None:
            problems.append(f"{r.path}: not in the expected list")
        elif want != r.sha256:
            problems.append(f"{r.path}: sha256 {r.sha256} does not match expected {want}")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m semtool.fetch_data",
        description=f"Download a sample of the NFFA-EUROPE SEM dataset ({RECORD_URL}).",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output folder (default: %(default)s)"
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=5,
        metavar="N",
        help="images per category (default: %(default)s)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CATEGORIES,
        default=list(CATEGORIES),
        metavar="NAME",
        help="categories to fetch (default: all 10)",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        default=DEFAULT_EXPECTED,
        help="sha256 list to verify against (default: the one shipped with semtool)",
    )
    parser.add_argument(
        "--update-expected",
        action="store_true",
        help="overwrite the expected sha256 list with what was downloaded",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.per_category < 1:
        parser.error("--per-category must be >= 1")

    failed = []
    for category in args.categories:
        start = time.perf_counter()
        try:
            paths = fetch_category(category, args.out, args.per_category)
        except (URLError, OSError, tarfile.TarError) as exc:
            print(f"{category:30s} FAILED: {exc}", file=sys.stderr)
            failed.append(category)
            continue
        elapsed = time.perf_counter() - start
        print(f"{category:30s} {len(paths):3d} images  ({elapsed:5.1f} s)")

    records = build_manifest(args.out, args.categories)
    if records:
        manifest_path = args.out / "manifest.csv"
        write_manifest(records, manifest_path)
        print(f"\nWrote {manifest_path} ({len(records)} images)")

    if args.update_expected:
        write_expected(records, args.expected)
        print(f"Updated {args.expected}")
    elif args.expected.is_file():
        problems = verify(records, read_expected(args.expected))
        for p in problems:
            print(f"MISMATCH {p}", file=sys.stderr)
        if problems:
            return 1
        print(f"Verified {len(records)} images against {args.expected}")
    else:
        print(f"No {args.expected} yet; run with --update-expected to create it")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
