# Vesuvius Hunt

*Part of my [Vesuvius Challenge work log](https://github.com/mh0pe/vesuvius-worklog).*

An [agent skill](SKILL.md) for reviewing proposed Greek writing in Herculaneum papyri. It compares ink maps across readers and depths, tests mirrored and opposite-face controls, and searches a local Greek corpus for plausible words. Each result is a hypothesis to check against the surface and the underlying scan.

## New B2 checkpoint

The [B2 paired adapter checkpoint](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired) builds on the frozen [original B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader). On 1,440 photograph crops with simulated damage, the paired model classified **1,022** correctly, the matched single-view model **1,014** and the original reader **730**. The eight-crop difference between adapters falls within the uncertainty of this test. Confidence intervals on rolled-papyrus comparisons span zero, and the benchmark does not measure word recovery on unread scrolls.

The skill uses original B2 by default to preserve the reference scores. To try the new checkpoint, use [`scripts/b2_adapters.py`](scripts/b2_adapters.py) (pinned to base manifest `dee02962...` and paired manifest `763b1898...`) or follow the [adapter comparison](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired#running-the-comparison) with its matching base weights. Adapters cover folds 0 and 3. Evaluate them separately with the same controls and record which checkpoint you used.

Additional protocol modules in this release:
- **[PhotoCraft display protocol](references/photocraft.md)** (`kit/photocraft/`): exact PhotoCraft `0.24.6` LUTs (`SCURVE_LUT`, `LEVELS_64_192_LUT`), `0` support-sentinel preservation, CLI SHA-256 verification, and paired front/back plates with CSV receipts.
- **[Mesh, seam, and ownership protocol](references/mesh.md)** (`kit/mesh/`): `tifxyz` auditing, `pos.npz` conversion, ASCII PLY topology check, tile-seam detection, `PlacementGuard` cross-gap/ownership enforcement, TIFF/PSD `8BIMLayr` tag `37724` visibility check, grid projection, and `64³` CT chunk-overlap check.
- **Optional native passage search** (`language/fast_search.c`): AVX-512 kernel with portable C99 fallback, auto-loaded by `language/rowsearch.py` and `language/search.py` when compiled.

**Key caveats (30–31 December):** In a fold-3 check, the adapted reader kept 4/4 leading classes at fixed boxes, but **3/4 changed when re-searching position**. On `PHerc. 841` blank-back controls, sharp models accepted **33/51 (65%)** under the canonical recipe and **15/51 (29%)** under Hecate (vs `4/60` and `1/60` on random noise). Always keep blank, back, and mirrored controls visible.

## Start with synthetic data

Use Python 3.12 on Linux. The standalone commands also work without an agent. For Codex, clone the skill into its discovery directory as shown below. Other clients can load the directory containing `SKILL.md`.

```sh
git clone https://github.com/mh0pe/vesuvius-hunt-skill.git "$HOME/.agents/skills/vesuvius-hunt"
cd "$HOME/.agents/skills/vesuvius-hunt"
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B scripts/smoke.py
```

The last command builds a synthetic vocabulary, fits a row, checks shuffled order and searches a synthetic passage. It runs offline and removes the temporary fixtures. Look for `Verified synthetic language assets` in the output.

For an image example, install the demo fold and save a generated job outside the checkout.

```sh
python scripts/setup_models.py --fold 3
WORK=$(mktemp -d)
python -B scripts/smoke.py --images --keep "$WORK/demo"
python scripts/check_job.py "$WORK/demo/job.json" --scroll demo
python kit/letters/letter_rule.py "$WORK/demo/job.json" "$WORK/scores.json" --scroll demo
```

The image test creates 20 synthetic maps, rejects an incorrect fold and checks the written, mirrored and back scores. Inspect `$WORK/scores.json` to see the output format. The artificial marks have no intended reading. An example agent prompt follows.

> Use $vesuvius-hunt to check the synthetic demo job. Compare the three views, explain any veto and stop before interpreting the marks as text.

## Review your own maps

1. **Check the material.** Start with the [review guide](references/review.md). Record the volume, surface revision, scale, orientation, permitted region and prior exposure. The [surface atlas](https://huggingface.co/datasets/mh0pe/vesuvius-megasheet-geometry) provides coordinates and support masks. Supply ink maps separately.
2. **Prepare the job.** Copy [job.json](examples/job.json) to a working directory. Paths resolve relative to that file. Supply registered Reader V3 and V5 grayscale PNGs on both faces at −8, −4, 0, +4 and +8 voxels. Confirm the written face and orientation from geometry. Use stored pixel coordinates in `signs`. A box supplies its center only.
3. **Select the fold.** Check the [fold table](SKILL.md#run-a-local-letter-job) and [training manifest](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/blob/main/training_manifest.json). Install a fold with `python scripts/setup_models.py --fold 0`, replacing 0 as needed. Run without `--fold` to build all four graphs for the separate row comparison.
4. **Test the marks.** Follow the [measurement protocol](references/protocol.md). Preserve your initial visual assessment and the negative controls. A numerical pass is a lead. Check the physical layer, visible strokes and alternative explanations before proposing a reading.
5. **Test a sequence.** The [language guide](language/README.md) explains how to build local models and a passage index from texts you may use. Keep suggested letters and textual parallels distinct from observed strokes.

## Data and reproducibility

The installer verifies the [pinned B2 release](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/tree/ea908da7fd4d47433dee93fef12a8511e1d79372), reassembles the Safetensors and checks the ONNX graphs against known SHA-256 digests. For offline setup use `--base-dir /path/to/pinned-snapshot`. Run `python scripts/setup_models.py --check` to verify all four graphs.

The repository excludes manuscript images, proposed readings, weights, compiled language files and source texts. The [CT guide](references/ct.md) explains local scan access and optional public-bucket reads. See [sources and terms](references/sources.md) for licenses and publication requirements. Keep manuscript data and results outside the checkout. Use synthetic inputs in bug reports.
