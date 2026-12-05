# SEM Image-Quality Toolkit

[![CI](https://github.com/JakubBartek/SEM-image-quality-toolkit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JakubBartek/SEM-image-quality-toolkit/actions/workflows/ci.yml)

Image-quality tools for scanning electron microscope (SEM) images, built with Python and OpenCV.

Fast SEM scans are noisy, samples drift between frames, focus has to be found automatically,
and scan electronics leave line artifacts. This toolkit simulates each of these problems on
clean SEM images, where the right answer is known, and measures how well standard
OpenCV techniques fix them, both in **image quality** and in **processing time**.

## Installation

Requires Python 3.11 or newer.

```bash
git clone <this-repo-url>
cd SEM-image-quality-toolkit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Usage

Denoise an image with one of four OpenCV filters (`gaussian`, `median`, `bilateral`, `nlm`):

```bash
semtool denoise scan.tif                          # Gaussian blur -> scan_gaussian.png (16-bit)
semtool denoise scan.tif -m nlm -o clean.png      # non-local means
semtool denoise scan.tif -m bilateral -n heavy    # strength tuned for heavy noise
semtool denoise scan.tif -m nlm -s 25             # explicit strength (h = 25 grey levels)
semtool denoise scan.jpg --crop-rows 178          # drop the NFFA info bar first
```

Without `--strength`, each filter uses the strength tuned for `--noise-level`
(`light`, `medium` (default) or `heavy`) in the [denoising benchmark](#results-denoising).
The default filter is the Gaussian blur: in the benchmark it was within 0.1 dB of the best
PSNR at every noise level and the fastest. Existing output files are only replaced with
`--force`. Run `semtool denoise --help` for all options.

## Data

Experiments use a small sample of the
[NFFA-EUROPE SEM dataset](https://b2share.eudat.eu/records/qtq9v-ys023) (18,577 SEM images
in 10 categories, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

```bash
python -m semtool.fetch_data                    # first 5 images of each category into data/raw/
python -m semtool.fetch_data --per-category 10 --categories Fibres Tips
```

The dataset is published as one tar archive per category (12.1 GB in total). The script reads
each archive as a stream and stops after the requested number of images, so a full sample
downloads only a few tens of MB. Archive order is fixed, so every run fetches the same images.
Each run writes a manifest, `data/raw/manifest.csv`, and checks every image against the SHA-256
hashes in `src/semtool/nffa_sample.sha256`. Images are never committed to this repository.

> R. Aversa, M. H. Modarres, S. Cozzini, R. Ciancio, A. Chiusole. *The first annotated set of
> scanning electron microscopy images for nanoscience.* Scientific Data 5, 180172 (2018).
> [doi:10.1038/sdata.2018.172](https://doi.org/10.1038/sdata.2018.172)

## Results: denoising

**Question:** for noisy SEM images, which OpenCV filter gives the best quality for its
runtime?

**Setup.** 50 images (5 from each of the 10 categories), cropped to 1024×590 to remove the
info bar. Each image gets simulated SEM noise at three levels: Poisson shot noise with 10, 30
or 100 detected electrons per pixel at full brightness (fewer electrons = faster scan = more
noise), plus Gaussian detector noise (σ = 0.01). Each filter is tuned separately for each
noise level: its strength parameter is swept and the value with the best median PSNR over
the 50 images is kept. Quality is the median over images; runtime is the median of 7 runs on
3 images.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/denoise_quality_vs_speed_dark.png">
  <img alt="Median PSNR against runtime for the four tuned filters at three noise levels. Gaussian and bilateral are within 0.15 dB of the best at every level in 2-9 ms; NLM is 150-190 times slower and never has the best PSNR." src="docs/figures/denoise_quality_vs_speed_light.png">
</picture>

Median PSNR (dB) / SSIM, with the tuned parameter. Best value in each column in bold.

| Method | Heavy noise (10 e⁻/px) | Medium noise (30 e⁻/px) | Light noise (100 e⁻/px) | Runtime |
|---|---|---|---|---:|
| Noisy input | 14.00 / 0.150 | 18.36 / 0.288 | 23.48 / 0.534 | – |
| Gaussian | 25.97 / **0.599** (σ = 2) | **27.82** / 0.659 (σ = 1.5) | 29.66 / 0.730 (σ = 1) | 2–3 ms |
| Median | 23.94 / 0.462 (k = 7) | 26.97 / 0.576 (k = 5) | 28.68 / 0.679 (k = 5) | 7–38 ms |
| Bilateral | **25.99** / 0.585 (σc = 1.0) | 27.70 / 0.668 (σc = 0.4) | **29.72** / 0.760 (σc = 0.15) | 6–9 ms |
| Non-local means | 24.97 / 0.552 (h = 45) | 27.25 / **0.672** (h = 30) | 29.38 / **0.763** (h = 20) | 360–380 ms |

**Findings**

- **Every filter recovers 5–12 dB** over the noisy input; the gain is largest at heavy noise.
- **The plain Gaussian blur is within 0.1 dB of the best PSNR at every noise level**, and it
  is the fastest filter at 2–3 ms per image.
- **Non-local means is 150–190× slower than the Gaussian blur and never has the best PSNR.** It does have the best
  SSIM at medium and light noise, so it keeps structure better than PSNR suggests (sharper
  particle edges in the example below), but it also leaves a patchy texture. At heavy noise
  its patch matching breaks down: the noise is larger than the differences between patches.
- **The bilateral filter only preserves edges when the noise is small.** Its tuned colour
  range grows with the noise, and at heavy noise it reaches σc = 1.0, the whole intensity
  range. At that setting the edge-stopping is nearly switched off, and the filter scores the
  same as a Gaussian blur.
- **The median filter is last at every noise level.** It is designed for isolated outlier
  pixels (salt-and-pepper noise), not for the shot noise of an SEM detector.

The example below shows the medium noise level on the most detailed 160×160 region of one
image (dB values are for the whole image):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/denoise_example_dark.png">
  <img alt="Zoomed crop of a biological SEM image: clean reference, noisy input, and the four filtered results with their PSNR." src="docs/figures/denoise_example_light.png">
</picture>

<details>
<summary>Tuning curves: PSNR against each filter's strength parameter</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/denoise_tuning_dark.png">
  <img alt="Median PSNR against the strength parameter of each filter, one line per noise level, with the tuned value circled." src="docs/figures/denoise_tuning_light.png">
</picture>

The best strength depends strongly on the noise level. A setting tuned for light noise does
almost nothing at heavy noise (NLM with h = 20 gains under 0.1 dB there), so comparing
untuned filters would be misleading.

</details>

**Caveats**

- The "clean" references are 8-bit JPEGs with their own noise and compression artifacts, so
  the scores measure closeness to that reference, not to the true sample. This favours
  smoothing filters.
- Parameters are tuned and scored on the same 50 images; there is no held-out set.
- Runtimes are from one machine (Intel laptop CPU, Windows 11, Python 3.14, OpenCV 5.1 using
  16 threads) and include the conversion to 8-bit that median (k ≥ 7) and NLM need.

**Reproduce**

```bash
pip install -e ".[analysis]"
python -m semtool.fetch_data                 # 50-image sample into data/raw/
python -m benchmarks.denoise_benchmark       # about 15 minutes; tables in results/
python -m benchmarks.denoise_figures         # figures in docs/figures/
```

`results/denoise_env.json` records the exact versions, thread count, seed and parameter grids.

## Development

```bash
pre-commit install         # run linting and formatting on every commit
pytest                     # run the test suite
ruff check . && ruff format --check .
```

Workflow conventions:

- One feature branch per change, merged into `main` with a pull request.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `build:`, `chore:`).
- CI runs linting and tests on Ubuntu and Windows for Python 3.11 and 3.14.

## Project layout

```
src/semtool/     library code and the `semtool` CLI
benchmarks/      experiment scripts that produce the results and figures above
docs/figures/    figures used in this README
tests/           pytest suite (synthetic images only; no dataset needed)
.github/         CI workflow
```

## License

[MIT](LICENSE)
