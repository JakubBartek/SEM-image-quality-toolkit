import cv2
import numpy as np
import pytest

from semtool import __version__
from semtool.cli import main
from semtool.denoise import METHODS, NOISE_LEVELS, TUNED_STRENGTH, denoise
from semtool.io import load_image

H, W = 96, 128


def test_version_flag_prints_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help_and_succeeds(capsys):
    assert main([]) == 0
    assert "usage: semtool" in capsys.readouterr().out


# --- semtool denoise --------------------------------------------------------


@pytest.fixture
def noisy_png(tmp_path):
    """8-bit noisy pattern written as PNG."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    clean = 0.5 + 0.3 * np.sin(x / 6) * np.cos(y / 9)
    rng = np.random.default_rng(0)
    noisy = np.clip(clean + rng.normal(0, 0.08, clean.shape), 0, 1)
    path = tmp_path / "scan.png"
    cv2.imwrite(str(path), np.round(noisy * 255).astype(np.uint8))
    return path


def test_tuned_strengths_cover_every_level_and_method():
    assert set(TUNED_STRENGTH) == set(NOISE_LEVELS)
    for strengths in TUNED_STRENGTH.values():
        assert set(strengths) == set(METHODS)


@pytest.mark.parametrize("method", sorted(METHODS))
def test_denoise_writes_output_matching_the_library(noisy_png, tmp_path, method, capsys):
    out = tmp_path / "out.png"

    code = main(["denoise", str(noisy_png), "-o", str(out), "--method", method])

    assert code == 0
    expected = denoise(load_image(noisy_png), method, TUNED_STRENGTH["medium"][method])
    np.testing.assert_allclose(load_image(out), expected, atol=0.5 / 65535 + 1e-6)
    assert method in capsys.readouterr().out


def test_denoise_default_output_name_and_bit_depth(noisy_png):
    assert main(["denoise", str(noisy_png)]) == 0

    out = noisy_png.with_name("scan_gaussian.png")
    raw = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16
    assert raw.shape == (H, W)


def test_denoise_explicit_strength_overrides_noise_level(noisy_png, tmp_path, capsys):
    out = tmp_path / "out.png"

    main(["denoise", str(noisy_png), "-o", str(out), "-m", "nlm", "-s", "12", "-n", "heavy"])

    expected = denoise(load_image(noisy_png), "nlm", 12)
    np.testing.assert_allclose(load_image(out), expected, atol=0.5 / 65535 + 1e-6)
    assert "h=12" in capsys.readouterr().out


@pytest.mark.parametrize("level", NOISE_LEVELS)
def test_denoise_noise_level_selects_tuned_strength(noisy_png, tmp_path, level, capsys):
    out = tmp_path / f"{level}.png"

    main(["denoise", str(noisy_png), "-o", str(out), "-m", "bilateral", "-n", level])

    value = TUNED_STRENGTH[level]["bilateral"]
    assert f"sigma_color={value:g}" in capsys.readouterr().out


def test_denoise_crop_rows_removes_bottom_rows(noisy_png, tmp_path):
    out = tmp_path / "out.png"

    main(["denoise", str(noisy_png), "-o", str(out), "--crop-rows", "16"])

    assert load_image(out).shape == (H - 16, W)


def test_denoise_jpeg_output_is_8_bit(noisy_png, tmp_path):
    out = tmp_path / "out.jpg"

    assert main(["denoise", str(noisy_png), "-o", str(out)]) == 0

    assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).dtype == np.uint8


def test_denoise_rejects_16_bit_jpeg(noisy_png, tmp_path, capsys):
    out = tmp_path / "out.jpg"

    code = main(["denoise", str(noisy_png), "-o", str(out), "--bit-depth", "16"])

    assert code == 1
    assert "JPEG" in capsys.readouterr().err
    assert not out.exists()


def test_denoise_refuses_to_overwrite_without_force(noisy_png, tmp_path, capsys):
    out = tmp_path / "out.png"
    out.write_bytes(b"precious")

    assert main(["denoise", str(noisy_png), "-o", str(out)]) == 1
    assert out.read_bytes() == b"precious"
    assert "--force" in capsys.readouterr().err

    assert main(["denoise", str(noisy_png), "-o", str(out), "--force"]) == 0
    assert out.read_bytes() != b"precious"


def test_denoise_never_overwrites_the_input(noisy_png, capsys):
    original = noisy_png.read_bytes()

    code = main(["denoise", str(noisy_png), "-o", str(noisy_png), "--force"])

    assert code == 1
    assert noisy_png.read_bytes() == original


def test_denoise_missing_input_is_a_clean_error(tmp_path, capsys):
    code = main(["denoise", str(tmp_path / "missing.tif"), "-o", str(tmp_path / "o.png")])

    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("semtool: error:")
    assert "Traceback" not in err


def test_denoise_invalid_strength_is_a_clean_error(noisy_png, tmp_path, capsys):
    code = main(
        ["denoise", str(noisy_png), "-o", str(tmp_path / "o.png"), "-m", "median", "-s", "4"]
    )

    assert code == 1
    assert "ksize" in capsys.readouterr().err


def test_denoise_unknown_method_is_a_usage_error(noisy_png):
    with pytest.raises(SystemExit) as exc:
        main(["denoise", str(noisy_png), "--method", "wiener"])
    assert exc.value.code == 2
