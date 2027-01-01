# Vesuvius Hunt

*Part of my [Vesuvius Challenge work log](https://github.com/mh0pe/vesuvius-worklog).*

*Companion research preprints: [Paper 02 (cross-resolution controls)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/02-negative-controls-cross-resolution-ink.md) · [Paper 04 (simulated vs photo transfer)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/04-simulated-stroke-and-photo-supervision-transfer.md) · [Paper 06 (written face from CT)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/06-identifying-written-face-from-ct-fibres-and-gaps.md) · [Paper 19 (34-scan surface census)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/19-papyrus-surface-area-census-34-scans.md).*

[![CI](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml/badge.svg)](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml)
[![Coverage](assets/coverage.svg)](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)

Vesuvius Hunt is an [agent skill](SKILL.md) and standalone CLI toolkit for testing proposed Greek letters and words in X-ray CT (computed tomography) ink maps of carbonized Herculaneum papyri. It compares predicted ink across two independent readers (`Reader V3` and `Reader V5`) and five surface depths, enforces mirrored and opposite-face negative controls so papyrus fiber artifacts do not masquerade as writing, and optionally searches a local Greek corpus for word fits and parallel passages. Every numerical pass is treated as a hypothesis to verify against the 3D surface geometry and raw CT volume.

## Table of Contents

- [New B2 Checkpoint & Protocol Modules](#new-b2-checkpoint--protocol-modules)
- [Prerequisites](#prerequisites)
- [Quick Start (Offline Synthetic Data)](#quick-start-offline-synthetic-data)
- [Docker](#docker)
- [Image & Adapter Workflow](#image--adapter-workflow)
- [Review Your Own Maps](#review-your-own-maps)
- [Data & Reproducibility](#data--reproducibility)
- [Limitations & When Not to Use](#limitations--when-not-to-use)
- [Contributing & Support](#contributing--support)
- [License & Attribution](#license--attribution)

## New B2 Checkpoint & Protocol Modules

The [B2 paired adapter checkpoint](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired) builds on the frozen [original B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader) (a 4-fold, 24-Greek-letter + blank-class image classifier). On 1,440 photograph crops with simulated damage, the paired model classified **1,022** correctly, the matched single-view model **1,014**, and the original reader **730**. The eight-crop difference between adapters falls within the uncertainty of this test. Confidence intervals on rolled-papyrus comparisons span zero, and the benchmark does not measure word recovery on unread scrolls.

The skill uses original B2 by default to preserve the reference scores. To try the new checkpoint, use [`scripts/b2_adapters.py`](scripts/b2_adapters.py) (pinned to base manifest `dee02962...` and paired manifest `763b1898...`) or follow the [adapter comparison](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired#running-the-comparison) with its matching base weights. Adapters cover folds 0 and 3. Evaluate them separately with the same controls and record which checkpoint you used.

Additional protocol modules in this release:

- **[PhotoCraft display protocol](references/photocraft.md)** (`kit/photocraft/`): exact PhotoCraft `0.24.6` LUTs (lookup tables: `SCURVE_LUT`, `LEVELS_64_192_LUT`), `0` support-sentinel preservation, CLI SHA-256 verification, and paired front/back plates with CSV receipts.
- **[Mesh, seam, and ownership protocol](references/mesh.md)** (`kit/mesh/`): `tifxyz` (3D surface coordinate mesh stored as XYZ GeoTIFFs) auditing, `pos.npz` conversion, ASCII PLY topology check, tile-seam detection, `PlacementGuard` cross-gap/ownership enforcement, TIFF/PSD `8BIMLayr` tag `37724` visibility check, grid projection, and `64³` CT chunk-overlap check.
- **[Geometry & turn-triage CLI](references/geometry-triage.md)** ([`scripts/geometry_triage.py`](scripts/geometry_triage.py)): thin CLI (`--mode {unwrap,coherence,turn-audit,mesh-qa}`) delegating to `vesuvius_core.fields` ([`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators)) and `turn_placement` / `geometry_qa` ([`mh0pe/cut-and-rejoin`](https://github.com/mh0pe/cut-and-rejoin)) when importable, with a compact pure-NumPy standalone fallback.
- **Optional native passage search** (`language/fast_search.c`): AVX-512 kernel with portable C99 fallback, auto-loaded by `language/rowsearch.py` and `language/search.py` when compiled.

**Key caveats (30–31 December):** In a fold-3 check, the adapted reader kept 4/4 leading classes at fixed boxes, but **3/4 changed when re-searching position**. On `PHerc. 841` blank-back controls, sharp models accepted **33/51 (65%)** under the canonical recipe and **15/51 (29%)** under Hecate (vs `4/60` and `1/60` on random noise). Always keep blank, back, and mirrored controls visible.

## Prerequisites

- **OS:** Linux (tested in CI on `ubuntu-latest`).
- **Python:** 3.12+ with dependencies listed in [`requirements.txt`](requirements.txt) (`numpy`, `scipy`, `opencv-python-headless`, `numba`, `numcodecs`, `onnxruntime`, `onnx`, `Pillow`, `safetensors`, `huggingface-hub`, `tifffile`).
- **Optional C compiler:** `gcc` or `clang` (`cc`) to build the optional `language/fast_search.c` accelerator (`libfast_search.so`).
- **Network:** Not required for offline synthetic checks or unit tests. Required only when downloading pinned B2 weights from Hugging Face via `scripts/setup_models.py`.

## Quick Start (Offline Synthetic Data)

The standalone commands work with or without an agent client. For Codex, clone into its skills discovery directory as shown below; other clients can load any directory containing [`SKILL.md`](SKILL.md).

```bash
git clone https://github.com/mh0pe/vesuvius-hunt-skill.git "$HOME/.agents/skills/vesuvius-hunt"
cd "$HOME/.agents/skills/vesuvius-hunt"
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B scripts/smoke.py
```

Expected output:

```text
Verified synthetic language assets, word fitting, order test and synthetic passage search.
```

`scripts/smoke.py` builds a synthetic vocabulary, fits a row, checks shuffled order, searches a synthetic passage, and deletes the temporary fixtures.

To verify the unit test suite (and optionally compile the C99 passage-search kernel):

```bash
cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
python -B language/test_local.py
python -m pip install pytest
python -m pytest -q tests
```

Expected output includes `Indexed 2 documents, 2 tokens`, `OK` from `language/test_local.py`, and all tests passing from `pytest`. Set `HUNT_DISABLE_FAST_SEARCH=1` to force the pure NumPy/SciPy fallback when comparing parity.

## Docker

Build and run the self-contained container image ([`Dockerfile`](Dockerfile)) to execute the C99 passage-search build and offline synthetic smoke suite without host Python setup:

```bash
docker build -t vesuvius-hunt-skill:ci .
docker run --rm vesuvius-hunt-skill:ci
```

To run the full unit test suite (or `NUMBA_DISABLE_JIT=1` coverage check) inside the container:

```bash
docker run --rm vesuvius-hunt-skill:ci python3 -m pytest -q tests
```

## Image & Adapter Workflow

For a complete offline image scoring example using fold 3 of the pinned B2 model, download the fold once and write a generated 20-map synthetic job outside the checkout:

```bash
python scripts/setup_models.py --fold 3
WORK=$(mktemp -d)
python -B scripts/smoke.py --images --keep "$WORK/demo"
python scripts/check_job.py "$WORK/demo/job.json" --scroll demo
python kit/letters/letter_rule.py "$WORK/demo/job.json" "$WORK/scores.json" --scroll demo
```

Expected console output:

```text
Full input structure OK. 20 PNGs, 320 × 320 pixels, 1 signs, B2 fold 3.
Declared written=rev back=fwd mirror=False turn=0.
Verify orientation against geometry, registration, support, pixel values and model identity separately. PNG checks cover structure and checksums only.
```

Followed by one summary line per sign from `letter_rule.py` and `Scores require visual and physical review.`. The generated `$WORK/scores.json` maps each sign name to its control views and decision fields (`status`, `passes`, `fold`, `fold_checked`, `provisional`, `reader_order`, `depths`, `alphabet`, `note`). The artificial marks have no intended reading.

Example agent prompt:

```text
Use $vesuvius-hunt to check the synthetic demo job. Compare the three views, explain any veto and stop before interpreting the marks as text.
```

## Review Your Own Maps

1. **Check the material.** Start with the [review guide](references/review.md). Record the volume, surface revision, scale, orientation, permitted region, and prior exposure. The [surface atlas](https://huggingface.co/datasets/mh0pe/vesuvius-megasheet-geometry) provides coordinates and support masks. Supply ink maps separately.
2. **Prepare the job.** Copy [`examples/job.json`](examples/job.json) to a working directory outside this checkout. Paths resolve relative to that file. Supply registered Reader V3 and V5 grayscale PNGs on both faces at `−8, −4, 0, +4, +8` voxels. Confirm the written face and orientation from geometry. Use stored pixel coordinates in `signs` (a box supplies its center only).
3. **Select the fold.** Check the [fold table](SKILL.md#run-a-local-letter-job) and [training manifest](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/blob/main/training_manifest.json). Install a fold with `python scripts/setup_models.py --fold 0` (replacing `0` as needed). Run without `--fold` to build all four graphs for the separate row comparison.
4. **Test the marks.** Follow the [measurement protocol](references/protocol.md). Preserve your initial visual assessment and the negative controls. A numerical pass is a lead—check the physical layer, visible strokes, and alternative explanations before proposing a reading.
5. **Test a sequence.** The [language guide](language/README.md) explains how to build local models and a passage index from texts you may use. Keep suggested letters and textual parallels distinct from observed strokes.

## Data & Reproducibility

The installer verifies the [pinned B2 release](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/tree/ea908da7fd4d47433dee93fef12a8511e1d79372), reassembles the Safetensors, and checks the ONNX graphs against known SHA-256 digests. For offline setup use `--base-dir /path/to/pinned-snapshot`. Run `python scripts/setup_models.py --check` to verify all four graphs.

The repository excludes manuscript images, proposed readings, weights, compiled language files, and source texts. The [CT guide](references/ct.md) explains local scan access and optional public-bucket reads. See [sources and terms](references/sources.md) for licenses and publication requirements.

## Limitations & When Not to Use

- **A numerical pass is never a confirmed reading.** `letter_rule.py` scores statistical evidence across depths and controls; it cannot prove physical ink presence, surface continuity across layers, or papyrological validity.
- **Input registration and fold exposure are checked outside the script.** `check_job.py` verifies PNG shapes, checksums, and fold routing only; verify actual training exclusions and surface layer continuity separately.
- **When not to use this:**
  - If you only have single-face or single-depth crops and cannot supply the opposite-face and mirrored negative controls required by the protocol (use `--provisional` only for exploratory scouting, never as a pass).
  - If you are generating ink maps from CT volumes rather than reviewing existing maps (use [`mh0pe/fast-ink-maps`](https://github.com/mh0pe/fast-ink-maps) or [`DomRusso2/reader-v5`](https://github.com/DomRusso2/reader-v5)).
  - If you need commercially licensed weights or training labels for restricted prize tracks — **Reader V5 and B2 weights are `CC BY-NC 4.0`**.

## Contributing & Support

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for developer setup, `NUMBA_DISABLE_JIT=1` coverage checks, and container verification. Open bugs, questions, or pull requests on [GitHub Issues](https://github.com/mh0pe/vesuvius-hunt-skill/issues). Before submitting a PR:

1. Run `python -B scripts/smoke.py`, `python -B language/test_local.py`, and `python -m pytest -q tests`.
2. Verify relative Markdown links and Table of Contents anchors resolve on disk.
3. **Data hygiene:** Never include unpublished readings, sealed or embargoed scroll coordinates (`PHerc. Paris 4`, `PHerc. 1447`), model weights, or raw `CC BY-NC 4.0` manuscript imagery in issues or PRs. Use synthetic fixtures only.

## License & Attribution

Source code in this repository is licensed under the **MIT License** ([`LICENSE`](LICENSE)). External model weights (`B2`, `B2 paired adapters`, `Reader V3`, `Reader V5`), corpora, and Vesuvius Challenge Open Data scans retain their own licenses documented in [`references/sources.md`](references/sources.md).
