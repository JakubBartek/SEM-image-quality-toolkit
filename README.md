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

```bash
semtool --version
semtool --help
```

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
tests/           pytest suite (synthetic images only; no dataset needed)
.github/         CI workflow
```

## License

[MIT](LICENSE)
