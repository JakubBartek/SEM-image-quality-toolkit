"""Tests for semtool.fetch_data. No network: archives are built in memory."""

import hashlib
import io
import tarfile

import cv2
import numpy as np
import pytest

from semtool import fetch_data
from semtool.fetch_data import (
    ImageRecord,
    build_manifest,
    category_url,
    extract_images,
    fetch_category,
    read_expected,
    safe_file_name,
    verify,
    write_expected,
    write_manifest,
)


def png_bytes(value: int = 0, size: int = 8) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((size, size), value, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def make_tar(entries: list[tuple[str, bytes | None]]) -> bytes:
    """Build an uncompressed tar in memory. ``None`` content means a directory."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, content in entries:
            info = tarfile.TarInfo(name)
            if content is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class StreamOnly(io.RawIOBase):
    """Non-seekable read-only stream, like an HTTP response. Counts bytes read."""

    def __init__(self, data: bytes):
        self._inner = io.BytesIO(data)
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, b):
        n = self._inner.readinto(b)
        self.bytes_read += n
        return n


def files_in(folder):
    return sorted(p.name for p in folder.iterdir())


# --- extract_images ---------------------------------------------------------


def test_extracts_first_n_images_in_archive_order(tmp_path):
    archive = make_tar([(f"Fibres/img_{i}.png", png_bytes(i)) for i in range(5)])

    paths = extract_images(io.BytesIO(archive), tmp_path, limit=3)

    assert [p.name for p in paths] == ["000_img_0.png", "001_img_1.png", "002_img_2.png"]
    assert files_in(tmp_path) == ["000_img_0.png", "001_img_1.png", "002_img_2.png"]
    assert paths[1].read_bytes() == png_bytes(1)


def test_skips_directories_and_non_images(tmp_path):
    archive = make_tar(
        [
            ("Fibres", None),
            ("Fibres/readme.txt", b"hello"),
            ("Fibres/Thumbs.db", b"\x00" * 10),
            ("Fibres/a.png", png_bytes()),
        ]
    )

    paths = extract_images(io.BytesIO(archive), tmp_path, limit=10)

    assert [p.name for p in paths] == ["000_a.png"]


@pytest.mark.parametrize("name", ["x.tif", "x.TIF", "x.tiff", "x.jpg", "x.JPEG", "x.png"])
def test_accepts_image_suffixes_case_insensitively(tmp_path, name):
    archive = make_tar([(name, png_bytes())])

    assert len(extract_images(io.BytesIO(archive), tmp_path, limit=1)) == 1


def test_returns_all_images_when_archive_has_fewer_than_limit(tmp_path):
    archive = make_tar([("a.png", png_bytes()), ("b.png", png_bytes())])

    assert len(extract_images(io.BytesIO(archive), tmp_path, limit=10)) == 2


@pytest.mark.parametrize("evil_name", ["../evil.png", "../../evil.png", "/tmp/evil.png"])
def test_member_paths_cannot_escape_output_folder(tmp_path, evil_name):
    out = tmp_path / "out" / "Fibres"
    archive = make_tar([(evil_name, png_bytes())])

    paths = extract_images(io.BytesIO(archive), out, limit=1)

    assert [p.name for p in paths] == ["000_evil.png"]
    assert paths[0].parent == out
    assert not (tmp_path / "out" / "evil.png").exists()
    assert not (tmp_path / "evil.png").exists()


def test_works_on_non_seekable_stream(tmp_path):
    archive = make_tar([("a.png", png_bytes()), ("b.png", png_bytes())])

    paths = extract_images(StreamOnly(archive), tmp_path, limit=2)

    assert len(paths) == 2


def test_stops_reading_once_limit_is_reached(tmp_path):
    # The whole point of streaming: a 1-image request must not read a 5 MB archive.
    big = b"\x00" * 1_000_000
    archive = make_tar([("first.png", png_bytes())] + [(f"{i}.png", big) for i in range(5)])
    stream = StreamOnly(archive)

    extract_images(stream, tmp_path, limit=1)

    assert stream.bytes_read < 100_000 < len(archive)


def test_skips_oversized_members(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_data, "MAX_IMAGE_BYTES", 100)
    archive = make_tar([("huge.png", b"\x00" * 1000), ("ok.png", png_bytes())])

    paths = extract_images(io.BytesIO(archive), tmp_path, limit=5)

    assert [p.name for p in paths] == ["000_ok.png"]


def test_leaves_no_partial_files(tmp_path):
    archive = make_tar([("a.png", png_bytes()), ("b.png", png_bytes())])

    extract_images(io.BytesIO(archive), tmp_path, limit=2)

    assert not any(name.endswith(".part") for name in files_in(tmp_path))


def test_rejects_non_positive_limit(tmp_path):
    with pytest.raises(ValueError):
        extract_images(io.BytesIO(make_tar([])), tmp_path, limit=0)


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ("Fibres/sample 01.tif", "sample_01.tif"),
        ("a\\b\\c.png", "c.png"),
        ("../../x.png", "x.png"),
        ("Fibres/ü€.jpg", "__.jpg"),
    ],
)
def test_safe_file_name(member, expected):
    assert safe_file_name(member) == expected


# --- fetch_category ---------------------------------------------------------


def test_fetch_category_requests_the_category_archive(tmp_path):
    archive = make_tar([("a.png", png_bytes()), ("b.png", png_bytes())])
    requests = []

    def fake_open(request, timeout):
        requests.append(request)
        return io.BytesIO(archive)

    paths = fetch_category("Fibres", tmp_path, limit=2, open_url=fake_open)

    assert len(paths) == 2
    assert all(p.parent == tmp_path / "Fibres" for p in paths)
    assert requests[0].full_url == category_url("Fibres")
    assert requests[0].get_header("User-agent") == "semtool-fetch-data"


def test_fetch_category_skips_download_when_enough_images_exist(tmp_path):
    folder = tmp_path / "Fibres"
    folder.mkdir()
    for i in range(3):
        (folder / f"{i:03d}_x.png").write_bytes(png_bytes())

    def must_not_open(*args, **kwargs):
        raise AssertionError("network must not be used")

    paths = fetch_category("Fibres", tmp_path, limit=3, open_url=must_not_open)

    assert len(paths) == 3


def test_category_url_points_at_record():
    assert category_url("Tips") == (
        "https://b2share.eudat.eu/records/qtq9v-ys023/files/Tips.tar?download=1"
    )


def test_category_url_rejects_unknown_category():
    with pytest.raises(ValueError):
        category_url("Cats")


# --- manifest and verification ----------------------------------------------


@pytest.fixture
def downloaded(tmp_path):
    """An output root with two categories of fake downloaded images."""
    for category, values in [("Fibres", [1, 2]), ("Tips", [3])]:
        folder = tmp_path / category
        folder.mkdir()
        for i, v in enumerate(values):
            (folder / f"{i:03d}_img.png").write_bytes(png_bytes(v))
    return tmp_path


def test_manifest_hashes_every_image_with_relative_posix_paths(downloaded):
    records = build_manifest(downloaded, ["Fibres", "Tips"])

    assert [r.path for r in records] == [
        "Fibres/000_img.png",
        "Fibres/001_img.png",
        "Tips/000_img.png",
    ]
    data = (downloaded / "Fibres" / "000_img.png").read_bytes()
    assert records[0].sha256 == hashlib.sha256(data).hexdigest()
    assert records[0].size == len(data)


def test_manifest_csv_has_header_and_one_row_per_image(downloaded, tmp_path):
    records = build_manifest(downloaded, ["Fibres", "Tips"])
    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "path,sha256,size"
    assert len(lines) == 1 + len(records)


def test_expected_file_round_trips(downloaded, tmp_path):
    records = build_manifest(downloaded, ["Fibres", "Tips"])
    path = tmp_path / "expected.sha256"

    write_expected(records, path)

    assert read_expected(path) == {r.path: r.sha256 for r in records}


def test_verify_passes_for_matching_hashes(downloaded):
    records = build_manifest(downloaded, ["Fibres", "Tips"])

    assert verify(records, {r.path: r.sha256 for r in records}) == []


def test_verify_allows_fetching_a_subset(downloaded):
    records = build_manifest(downloaded, ["Fibres", "Tips"])
    expected = {r.path: r.sha256 for r in records}
    expected["Powder/000_img.png"] = "0" * 64  # listed but not downloaded

    assert verify(records[:1], expected) == []


def test_verify_reports_changed_and_unexpected_images(downloaded):
    records = build_manifest(downloaded, ["Fibres", "Tips"])
    expected = {r.path: r.sha256 for r in records[:2]}
    expected[records[0].path] = "0" * 64

    problems = verify(records, expected)

    assert len(problems) == 2
    assert "does not match" in problems[0]
    assert "not in the expected list" in problems[1]


def test_read_expected_ignores_comments_and_blank_lines(tmp_path):
    path = tmp_path / "expected.sha256"
    path.write_text("# NFFA sample\n\nABC123  Fibres/000_a.png\n", encoding="utf-8")

    assert read_expected(path) == {"Fibres/000_a.png": "abc123"}


def test_records_are_immutable():
    record = ImageRecord(path="a.png", sha256="x", size=1)

    with pytest.raises(AttributeError):
        record.size = 2


# --- command line -----------------------------------------------------------


@pytest.fixture
def fake_server(monkeypatch):
    """Serve a tiny archive per category instead of hitting B2SHARE."""
    archives = {
        c: make_tar([(f"{c}/{i}.png", png_bytes(10 * n + i)) for i in range(3)])
        for n, c in enumerate(fetch_data.CATEGORIES)
    }

    def fake_open(request, timeout):
        category = request.full_url.rsplit("/", 1)[-1].split(".tar")[0]
        if category == "Tips":
            raise fetch_data.URLError("connection refused")
        return io.BytesIO(archives[category])

    monkeypatch.setattr(fetch_data, "urlopen", fake_open)


def run_main(tmp_path, *extra):
    out = tmp_path / "raw"
    expected = tmp_path / "expected.sha256"
    code = fetch_data.main(["--out", str(out), "--expected", str(expected), *extra])
    return code, out, expected


def test_main_downloads_writes_manifest_and_expected(fake_server, tmp_path):
    code, out, expected = run_main(
        tmp_path, "--per-category", "2", "--categories", "Fibres", "Powder", "--update-expected"
    )

    assert code == 0
    assert len(list((out / "Fibres").iterdir())) == 2
    assert (out / "manifest.csv").is_file()
    assert len(read_expected(expected)) == 4


def test_main_verifies_against_expected_on_later_runs(fake_server, tmp_path):
    run_main(tmp_path, "--categories", "Fibres", "--update-expected")

    code, _, _ = run_main(tmp_path, "--categories", "Fibres")

    assert code == 0


def test_main_fails_when_an_image_changed(fake_server, tmp_path):
    # Fetch fewer images than the archive holds, so the second run does not
    # re-download and silently repair the tampered file.
    args = ("--categories", "Fibres", "--per-category", "2")
    _, out, _ = run_main(tmp_path, *args, "--update-expected")
    next((out / "Fibres").glob("000_*")).write_bytes(b"tampered")

    code, _, _ = run_main(tmp_path, *args)

    assert code == 1


def test_main_continues_after_a_failed_category_and_reports_it(fake_server, tmp_path, capsys):
    code, out, _ = run_main(tmp_path, "--categories", "Tips", "Fibres")

    assert code == 1
    assert (out / "Fibres").is_dir()
    assert "Tips" in capsys.readouterr().err


def test_main_rejects_non_positive_per_category(tmp_path):
    with pytest.raises(SystemExit):
        run_main(tmp_path, "--per-category", "0")
