# Vesuvius Hunt

*Part of my **Vesuvius Challenge** open-source portfolio: [vesuvius-worklog](https://github.com/mh0pe/vesuvius-worklog) · [fast-ink-maps](https://github.com/mh0pe/fast-ink-maps) · [vesuvius-accelerators](https://github.com/mh0pe/vesuvius-accelerators) · [**vesuvius-hunt-skill**](https://github.com/mh0pe/vesuvius-hunt-skill) · [marks-between-scans](https://github.com/mh0pe/marks-between-scans) · [cut-and-rejoin](https://github.com/mh0pe/cut-and-rejoin) · [faster-herculex](https://github.com/mh0pe/faster-herculex) · [awesome-project-vesuvius](https://github.com/mh0pe/awesome-project-vesuvius) · [Research Preprints](https://github.com/mh0pe/vesuvius-worklog/tree/main/papers)*

[![CI](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml/badge.svg)](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml)
[![Coverage](assets/coverage.svg)](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-136%20passed-2ea44f.svg)](https://github.com/mh0pe/vesuvius-hunt-skill/actions/workflows/ci.yml)

> **Companion research preprints:**
> - **00** — [Reassessment of 1,109 methods set aside](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/00-reassessment-of-methods-set-aside.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/00-reassessment-of-methods-set-aside.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/00-reassessment-of-methods-set-aside.tex))
> - **02** — [Negative controls for cross-resolution ink](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/02-negative-controls-cross-resolution-ink.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/02-negative-controls-cross-resolution-ink.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/02-negative-controls-cross-resolution-ink.tex))
> - **04** — [Simulated-stroke and photo supervision transfer](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/04-simulated-stroke-and-photo-supervision-transfer.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/04-simulated-stroke-and-photo-supervision-transfer.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/04-simulated-stroke-and-photo-supervision-transfer.tex))
> - **06** — [Identifying written face from CT fibres and gaps](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/06-identifying-written-face-from-ct-fibres-and-gaps.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/06-identifying-written-face-from-ct-fibres-and-gaps.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/06-identifying-written-face-from-ct-fibres-and-gaps.tex))
> - **07** — [Executable research protocols and fault detection](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/07-executable-research-protocols-and-fault-detection.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/07-executable-research-protocols-and-fault-detection.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/07-executable-research-protocols-and-fault-detection.tex))
> - **08** — [Repeatability of letter identifications after retracing](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/08-repeatability-of-letter-identifications-after-retracing.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/08-repeatability-of-letter-identifications-after-retracing.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/08-repeatability-of-letter-identifications-after-retracing.tex))
> - **09** — [Mirror-asymmetry test for writing on ink maps](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/09-mirror-asymmetry-test-for-writing-on-ink-maps.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/09-mirror-asymmetry-test-for-writing-on-ink-maps.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/09-mirror-asymmetry-test-for-writing-on-ink-maps.tex))
> - **11** — [Physical signs and blank-face controls (ink vs. fibre)](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/11-physical-signs-and-blank-face-controls-ink-vs-fibre.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/11-physical-signs-and-blank-face-controls-ink-vs-fibre.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/11-physical-signs-and-blank-face-controls-ink-vs-fibre.tex))
> - **16** — [Repeatability of blinded vision-model sheet continuity](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/16-repeatability-of-blinded-vision-model-sheet-continuity.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/16-repeatability-of-blinded-vision-model-sheet-continuity.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/16-repeatability-of-blinded-vision-model-sheet-continuity.tex))
> - **19** — [Papyrus surface-area census across 34 scans](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/19-papyrus-surface-area-census-34-scans.md) ([PDF](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/pdf/19-papyrus-surface-area-census-34-scans.pdf) · [TeX](https://github.com/mh0pe/vesuvius-worklog/blob/main/papers/latex/19-papyrus-surface-area-census-34-scans.tex))

**Vesuvius Hunt** is an [agent skill](SKILL.md) and standalone CLI toolkit for testing proposed Greek letters and words in X-ray CT (computed tomography) ink maps of carbonized Herculaneum papyri. It enforces run-level preflight and teardown guards, compares predicted ink across two independent readers (`Reader V3` and `Reader V5`) and five surface depths, audits false positives on mirrored, opposite-face, and shifted negative controls, packages blind visual review views, and optionally searches a local Greek corpus for word fits and parallel passages. Every numerical pass is treated as a hypothesis to verify against 3D surface geometry and raw CT volume.

## Falsification-Gate Pipeline

```mermaid
flowchart TD
  G1["Preflight & Run Guards (check_job.py, check_run.py)"] --> G2["Geometry & Layer QA (kit/mesh, geometry_triage.py)"]
  G2 --> G3["Dual-Reader 5-Depth Scoring (letter_rule.py — V3, V5, B2, Best & Average)"]
  G3 --> G4["Null Audit (null_audit.py — Mirror, Back, Shifted)"]
  G4 --> G5["Blind Review (blind_pack.py — Shuffled Views, readings.py — Two Readers & a Third)"]
  G5 --> G6["Frozen Corpus & Language Fit (language/ — Shuffled Rows)"]
  G1 -.-> W["Lost-Letter Attrition (where_lost.py)"]
  G3 -.-> W
  G6 -.-> W
  G1 -.-> H1["Stop (bad checksum, missing cover, or budget exceeded)"]
  G4 -.-> H2["Stop (noise passes at front rate)"]
  G5 -.-> H3["Stop (missed knowns or control false positives)"]
```

## Table of Contents

- [Falsification-Gate Pipeline](#falsification-gate-pipeline)
- [Run Guards, Null Audits, Blind Packs & Lost-Letter Attrition](#run-guards-null-audits-blind-packs--lost-letter-attrition)
- [Multi-Reader Evidence Fusion & Layered 3D Export](#multi-reader-evidence-fusion--layered-3d-export)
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

## Run Guards, Null Audits, Blind Packs & Lost-Letter Attrition

The run-guard toolkit (documented in full in [`references/run-guards.md`](references/run-guards.md)) operates directly on [`letter_rule.py`](kit/letters/letter_rule.py) job files without loading any ML model. It keeps records, packs, and answer keys outside this checkout and refuses to write inside it.

| Script / Config | Subcommands / Role | What It Enforces |
| --- | --- | --- |
| [`scripts/check_run.py`](scripts/check_run.py) | `before`, `list`, `after` | Verifies map SHA-256 checksums (`sums`), scroll/sheet identity, wanted-area papyrus coverage (`least_cover`), eye-checked `ink`/`bare` anchors, and pilot-scaled time/cost limits before a run; records provider listings (`run.machines.json`) and refuses completion until results checksums arrive and every rented machine/disk disappears from the same listing command. |
| [`scripts/null_audit.py`](scripts/null_audit.py) | `make`, `rows`, `count` | Generates full-rule `mirror`, `back`, and `shifted` (3.5–10 mm clear) control jobs (or shuffled row files for word/row tests), checks matching folds/readers/depths, counts one-way letters (`ΒΓΕΖΚΝΞΡΣ`) on mirror controls, and reports exact Fisher tests and 95% binomial CIs alongside what noise alone would yield on the front. With `--average` it counts only letters that also pass on the average of all 75 placements. |
| [`scripts/blind_pack.py`](scripts/blind_pack.py) | `make`, `score` | Cuts uniform dark-on-light crops with a 5 mm scale bar, center ticks, and blue missing-support mask; mixes candidates, known letters, and matched `back`/`mirror`/`shifted` controls under numbered PNGs with `QUESTION.txt` while storing the key separately; scores reader agreement, known-letter recall, and false letters on controls. |
| [`scripts/readings.py`](scripts/readings.py) | `draw`, `compare`, `settle` | Draws what a reader saw as an SVG overlay, each stroke with its own changing width, confidence as color and later rounds dashed; matches the letters of two readers within 1.5 mm; gives a third reader the open places without names, mixed with agreed ones; takes a name only from two of three readers and keeps every other place as open (see [reading a view by eye](references/reading.md)). |
| [`scripts/where_lost.py`](scripts/where_lost.py) | CLI attrition table | Traces already-settled `known.json` letters step by step from `sheet` (papyrus support) and `map` (stroke contrast) through `letter` scoring and later stages (`NAME=FILE`), showing which stage loses the most letters and flagging letters that disappear at scoring and reappear from language context. |
| [`scripts/guards_demo.py`](scripts/guards_demo.py) | End-to-end synthetic demo | Draws a synthetic 20-map sheet and runs `null_audit.py`, `check_run.py`, `where_lost.py`, and `blind_pack.py` on made-up scores in a single command (`python -B scripts/guards_demo.py "$WORK/guards-demo"`). |
| [`examples/run.json`](examples/run.json) | Run-record template | Template configuring `jobs`, `sums`, `least_cover`, `pilot`, `start_minutes`, `machines`, `dollars_per_hour`, `limit`, `rented`, `results`, and `spent`. |

Run the full synthetic guard walkthrough outside this checkout:

```bash
WORK=$(mktemp -d)
python -B scripts/guards_demo.py "$WORK/guards-demo"
```

*Design credit:* The run guards take up ideas from the [Villa Agent Toolkit](https://github.com/rk23/villa-agent-toolkit) by rk23 (posted 29 December 2026): pre-run checks, null-control audits, blind review panels, and stage-by-stage loss tables. Because that toolkit showed no license on 1 January 2027, no text or code was copied; all scripts here were written anew for Greek letters on ink maps (see [`references/sources.md`](references/sources.md)).

## Multi-Reader Evidence Fusion & Layered 3D Export

Two scroll-agnostic, MIT-licensed modules under `kit/` depend only on NumPy, SciPy, and the Python standard library (no `trimesh`, `vtk`, or external JavaScript CDN dependencies):

| Module | Functions | What It Provides |
| --- | --- | --- |
| [`kit/evidence_fusion.py`](kit/evidence_fusion.py) | `auto_level_layer`, `sum_log_odds`, `strongest_plate`, `relative_stroke_mask`, `contrast_and_ghost_metrics`, `export_variable_width_svg` | Per-layer papyrus-median auto-leveling (keeping faint below-baseline values unclipped and `0`/`NaN` sentinels as `NaN`), additive log-odds multi-reader/multi-depth fusion, elementwise strongest-evidence view with `reader_argmax` attribution, connected-component relative half-height stroke thresholding that preserves faint ghost strokes, matched-support clear/ghost/blank contrast metrics, and standalone XML-escaped variable-width SVG heatmap export. |
| [`kit/layered_3d.py`](kit/layered_3d.py) | `LayerMesh`, `build_layered_mesh`, `export_glb`, `export_stl`, `export_layered_html` | Pure-NumPy/SciPy extraction of partitioned triangle meshes from 2D `(L, H, W)` or 3D `(L, D, H, W)` stacks with optional `(H, W, 3)` `tifxyz`-style coordinates (matching [`kit/mesh/tifxyz.py`](kit/mesh/tifxyz.py)), spec-compliant binary glTF 2.0 (`.glb`) export with named mesh nodes and RGBA attributes, binary `STL` export (`84 + 50 * n_tri` bytes) with outward face normals, and a self-contained offline HTML5 Canvas 3D viewer with toggleable layers, drag-to-orbit, zoom, and rolled/flat projection switching. |

## New B2 Checkpoint & Protocol Modules

The [B2 paired adapter checkpoint](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired) builds on the frozen [original B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader) (a 4-fold, 24-Greek-letter + blank-class image classifier). On 1,440 photograph crops with simulated damage, the paired model classified **1,022** correctly, the matched single-view model **1,014**, and the original reader **730**. The eight-crop difference between adapters falls within the uncertainty of this test. Confidence intervals on rolled-papyrus comparisons span zero, and the benchmark does not measure word recovery on unread scrolls.

The skill uses original B2 by default to preserve the reference scores. To try the new checkpoint, use [`scripts/b2_adapters.py`](scripts/b2_adapters.py) (pinned to base manifest `dee02962...` and paired manifest `763b1898...`) or follow the [adapter comparison](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired#running-the-comparison) with its matching base weights. Adapters cover folds 0 and 3. Evaluate them separately with the same controls and record which checkpoint you used.

The [fine-tuned B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-finetuned) (1 January 2027) learnt further on 2,575 letters of rolled scrolls and on blank papyrus. On 2,001 places on the backs of sheets it gave **2%** a letter share of .5 or more, original B2 **62%**. On 1,076 letters of scrolls it had not been taught on, it was right first in **89%**, the original in **81%**. The kit's pass marks were set for original B2, so don't swap the weights. Run the fine-tuned version with the script and the table of chances on its page, and report it beside the original.

**Best placement and average (1 January 2027).** `letter_rule.py` keeps the best of 75 placements on each map. With three ink readers at one depth, that let **13.7%** of 3,957 places on blank backs pass. Asking the average of all 75 as well let **1.0%** pass, and 98% of the letters that passed were right. Each result now says `holds_on_average`, and a letter without it is a lead ([table](references/run-guards.md#the-best-of-75-placements)).

Additional protocol modules in this release:

- **[Reading a view by eye](references/reading.md)** ([`scripts/readings.py`](scripts/readings.py)): the order of work before any model speaks, outlines with several widths, two readers and a third, and what flatters a reading.
- **[PhotoCraft display protocol](references/photocraft.md)** (`kit/photocraft/`): exact PhotoCraft `0.24.6` LUTs (`SCURVE_LUT`, `LEVELS_64_192_LUT`), `0` support-sentinel preservation, CLI SHA-256 verification, and paired front/back plates with CSV receipts.
- **[Mesh, seam, and ownership protocol](references/mesh.md)** (`kit/mesh/`): `tifxyz` (3D surface coordinate mesh stored as XYZ GeoTIFFs) auditing, `pos.npz` conversion, ASCII PLY topology check, tile-seam detection, `PlacementGuard` cross-gap/ownership enforcement, TIFF/PSD `8BIMLayr` tag `37724` visibility check, grid projection, and `64³` CT chunk-overlap check.
- **[Geometry & turn-triage CLI](references/geometry-triage.md)** ([`scripts/geometry_triage.py`](scripts/geometry_triage.py)): thin CLI (`--mode {unwrap,coherence,turn-audit,mesh-qa}`) delegating to `vesuvius_core.fields` ([`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators)) and `turn_placement` / `geometry_qa` ([`mh0pe/cut-and-rejoin`](https://github.com/mh0pe/cut-and-rejoin)) when importable, with a compact pure-NumPy standalone fallback.
- **[Run guards and noise checks](references/run-guards.md)**: pre/post run gating, null-control audits, blind visual packs, and known-letter attrition tables (summarized [above](#run-guards-null-audits-blind-packs--lost-letter-attrition)).
- **Optional native passage search** (`language/fast_search.c`): AVX-512 kernel with portable C99 fallback, auto-loaded by `language/rowsearch.py` and `language/search.py` when compiled.

> **Key caveats (30–31 December):** In a fold-3 check, the adapted reader kept **4/4** leading classes at fixed boxes, but **3/4 changed when re-searching position**. On `PHerc. 841` blank-back controls, sharp models accepted **33/51 (65%)** under the canonical recipe and **15/51 (29%)** under Hecate (vs `4/60` and `1/60` on random noise). Always keep blank, back, and mirrored controls visible.

## Prerequisites

- **OS:** Linux (tested in CI on `ubuntu-latest`).
- **Python:** 3.12+ with dependencies listed in [`requirements.txt`](requirements.txt) (`numpy`, `scipy`, `opencv-python-headless`, `numba`, `numcodecs`, `onnxruntime`, `onnx`, `Pillow`, `safetensors`, `huggingface-hub`, `tifffile`).
- **Optional C compiler:** `gcc` or `clang` (`cc`) to build the optional `language/fast_search.c` accelerator (`libfast_search.so`).
- **Network:** Not required for offline synthetic checks or unit tests. Required only when downloading pinned B2 weights from Hugging Face via [`scripts/setup_models.py`](scripts/setup_models.py).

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
Verified run guards, null audit, blind pack and lost-letter table on a made-up sheet.
```

`scripts/smoke.py` builds a synthetic vocabulary, fits a row, checks shuffled order, searches a synthetic passage, runs the guards on a made-up sheet, and deletes the temporary fixtures.

To verify the unit test suite (and optionally compile the C99 passage-search kernel):

```bash
cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm
python -B language/test_local.py
python -m pip install pytest pytest-cov
NUMBA_DISABLE_JIT=1 python -m pytest --cov=scripts --cov=language --cov=kit --cov-config=.coveragerc --cov-fail-under=95 tests
```

Expected output includes `Indexed 2 documents, 2 tokens`, `OK` from `language/test_local.py`, and **141 passed** at **99.90%** statement coverage across all 81 non-test modules. One of the tests is skipped unless [`vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators) lies beside this checkout. Set `HUNT_DISABLE_FAST_SEARCH=1` to force the pure NumPy/SciPy fallback when comparing parity.

## Docker

Build and run the self-contained container image ([`Dockerfile`](Dockerfile)) to execute the C99 passage-search build and offline synthetic smoke suite without host Python setup:

```bash
docker build -t vesuvius-hunt-skill:ci .
docker run --rm vesuvius-hunt-skill:ci
```

To run the full unit test suite inside the container:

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

Followed by one summary line per sign from `letter_rule.py` and `Scores require visual and physical review.`. The generated `$WORK/scores.json` maps each sign name to its control views and decision fields (`status`, `passes`, `holds_on_average`, `fold`, `fold_checked`, `provisional`, `reader_order`, `depths`, `alphabet`, `note`). The artificial marks have no intended reading.

Example agent prompt:

```text
Use $vesuvius-hunt to check the synthetic demo job. Compare the three views, explain any veto and stop before interpreting the marks as text.
```

## Review Your Own Maps

1. **Check the material.** Start with the [review guide](references/review.md). Record the volume, surface revision, scale, orientation, permitted region, and prior exposure. The [surface atlas](https://huggingface.co/datasets/mh0pe/vesuvius-megasheet-geometry) provides coordinates and support masks. Supply ink maps separately.
2. **Prepare the job and run guard.** Copy [`examples/job.json`](examples/job.json) and [`examples/run.json`](examples/run.json) to a working directory outside this checkout. Paths resolve relative to those files. Supply registered Reader V3 and V5 grayscale PNGs on both faces at `−8, −4, 0, +4, +8` voxels, confirm the written face and orientation from geometry, and run `scripts/check_run.py before` before launching expensive batches.
3. **Select the fold.** Check the [fold table](SKILL.md#run-a-local-letter-job) and [training manifest](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/blob/main/training_manifest.json). Install a fold with `python scripts/setup_models.py --fold 0` (replacing `0` as needed). Run without `--fold` to build all four graphs for the separate row comparison.
4. **Test the marks and audit noise.** Follow the [measurement protocol](references/protocol.md). Preserve your initial visual assessment and negative controls, [count how often noise passes](references/run-guards.md#how-often-does-noise-pass) with `scripts/null_audit.py`, and use [`scripts/where_lost.py`](scripts/where_lost.py) to locate where known letters drop out.
5. **Run a blind check and test sequences.** Have [two readers outline a view and a third settle it](references/reading.md). Generate a shuffled review pack with [`scripts/blind_pack.py`](scripts/blind_pack.py) for a fresh reader, then consult the [language guide](language/README.md) to build local models and a passage index from texts you may use. Keep suggested letters and textual parallels distinct from observed strokes.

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
3. **Data hygiene:** Never include unpublished readings, sealed or embargoed scroll coordinates (restricted or unannounced material), model weights, or raw `CC BY-NC 4.0` manuscript imagery in issues or PRs. Use synthetic fixtures only.

## License & Attribution

Source code in this repository is licensed under the **MIT License** ([`LICENSE`](LICENSE)). External model weights (`B2`, `B2 paired adapters`, `B2 fine-tuned`, and `Reader V5` are **`CC BY-NC 4.0`**; `Reader V3` is `MIT`), corpora, and Vesuvius Challenge Open Data scans retain their own licenses documented in [`references/sources.md`](references/sources.md).

Open CT scroll scans are produced by the **EduceLab-Scrolls** initiative ([`arXiv:2304.02084`](https://doi.org/10.48550/arXiv.2304.02084)) under the [Vesuvius Challenge data terms](https://scrollprize.org/data).
