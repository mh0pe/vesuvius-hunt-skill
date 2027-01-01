# Contributing to Vesuvius Hunt

Thank you for helping improve [`vesuvius-hunt-skill`](README.md). Every change should preserve deterministic offline verification, negative-control discipline, and strict manuscript data hygiene.

## Environment Setup

Use Python 3.12+ on Linux and install the pinned runtime and test dependencies:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pytest pytest-cov
cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
```

## Running Tests & Smoke Checks

Run the unit test suite, local synthetic passage-search check, and end-to-end synthetic smoke test before opening a pull request:

```bash
python -m pytest -q tests
python -B language/test_local.py
python -B scripts/smoke.py
```

Set `HUNT_DISABLE_FAST_SEARCH=1` when testing parity between the compiled C99 kernel (`language/fast_search.c`) and the pure NumPy/SciPy fallback.

## Measuring Coverage (`NUMBA_DISABLE_JIT=1`)

Several dynamic-programming and beam-decoding routines in `kit/` use `@numba.njit`. To let CPython trace every statement inside those kernels, run `pytest-cov` with `NUMBA_DISABLE_JIT=1` and [`.coveragerc`](.coveragerc):

```bash
cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
NUMBA_DISABLE_JIT=1 PYTHONDONTWRITEBYTECODE=1 python -m pytest \
  --cov=scripts --cov=language --cov=kit \
  --cov-config=.coveragerc \
  --cov-report=term-missing \
  --cov-fail-under=95 \
  tests
```

All 77 non-test Python modules across `scripts/`, `language/`, and `kit/` are tracked in `.coveragerc`, and pull requests must keep total statement coverage at **95% or higher**. Do not add `# pragma: no cover` annotations to bypass untested branches; write deterministic offline synthetic fixtures instead.

## Docker Build & Verification

Verify the container build and default offline smoke command with [`Dockerfile`](Dockerfile):

```bash
docker build -t vesuvius-hunt-skill:ci .
docker run --rm vesuvius-hunt-skill:ci
```

You can also run the full test suite inside the image:

```bash
docker run --rm vesuvius-hunt-skill:ci python3 -m pytest -q tests
```

## Synthetic-Only Data Hygiene Rule

All tests, examples, bug reports, and pull requests **must use wholly synthetic fixtures**:

- **No unpublished readings:** Never commit proposed Greek words, transcriptions, or papyrological claims from unread scroll passages.
- **No sealed or embargoed coordinates:** Never include coordinates, crops, masks, or identifiers from `PHerc. Paris 4`, `PHerc. 1447`, or other restricted material.
- **No raw `CC BY-NC 4.0` images or weights:** Never commit manuscript ink-map PNGs/TIFFs, CT slices, ONNX/Safetensors model checkpoints (`B2`, `Reader V3`, `Reader V5`), or corpus dumps. Review [`references/sources.md`](references/sources.md) and [`LICENSE`](LICENSE) for licensing boundaries.

## Documentation Checks

Ensure all relative Markdown links resolve on disk, Table of Contents `#anchor` targets match section headings, and every fenced code block declares a language tag (`bash`, `json`, `text`, `python`).
