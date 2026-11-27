# SEM Image-Quality Toolkit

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

Experiments use a small subset of the NFFA-Europe SEM dataset (about 22,000 SEM images in
10 categories). Images are downloaded locally into `data/` and are not committed to this
repository.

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
