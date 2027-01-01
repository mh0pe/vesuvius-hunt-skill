# Scope, controls and decisions

Apply these checks with the [measurement protocol](protocol.md). They incorporate the later corrections for language testing, megasheet intake and independent review.

## Decide what can be opened

1. Identify the assignment, input revision, permitted region, research use and applicable restrictions. Keep software checks and manuscript interpretation separate. If your project has paused a search, respect the pause.
2. Work from a scoped inventory. Keep sealed data, hidden labels, blind keys, held placements and their metadata closed. Never seek out a withheld location. Clip the entire footprint, including context, processing halos, controls and CT requests, before access. If a safe subset cannot be established, defer that part.
3. Preserve test-only, reading-only, pilot, training-history, license and embargo restrictions. Log authorized exposure privately. Never use evaluation data to train, choose parameters, select examples or set a new rule. Keep private images, V5 maps and derivatives, weights, restricted locations, credentials and download details out of Git. Retain the V5 attribution to Domenico Russo and CC BY-NC 4.0 in private provenance.
4. Check existing coverage, failed trials and in-flight work without exposing candidate labels to a fresh reviewer. Reuse prior measurements for identical inputs. A new chart name, overlap, re-export or repeated source is insufficient reason to repeat a test. Record what new evidence would change each decision before opening the next view.
5. Stay within the assigned work. Paid compute, new tracing or map generation, queue changes, sharing and publication require applicable authorization. Never divert active work or distribute private evidence. For methods research use general terms only.

## Preserve the physical source

Bind the exact original key, occurrence, literal cut suffix, group, sheet, revision and digests before lookup or caching. Verify archive and member integrity, typed channels, grid, depth signs, pitch and common support. Stop the affected comparison on an ambiguous source, conflicting samples or missing support, even if the expected number of files arrived.

Separate direct source pixels from preview or mixed attribution. Keep both sources at overlaps until ownership is established. A display placement is distinct from a physical join. Keep `across_gaps`, `APART`, uncertain, competing and unconfirmed intervals separate (enforced by `PlacementGuard` in [mesh.md](mesh.md)). Never traverse a held contact using overlap, repeated labels or apparent CT continuity. Where attribution fails, use eligible uncontested source interiors independently.

Use the typed stack for measurements and the layered display for inspection (verify visibility via `inspect_tiff_layers` for TIFF tag `37724`). Preserve each untouched written channel, matched reverse, support mask, single-depth response, corrected gray and signed difference. If reverting a correction, subtract that reader's exact signed difference in signed arithmetic on valid pixels and check against the original. Preserve placement and joined versions independently. Use calibration tied to the exact source. When comparing a changed back alone, keep the original scale fixed.

For a three-depth product begin at zero with +4 beside it and retain −4. Compare strict, corrected and broad views. Never manufacture missing depths. Three depths support scouting only under the five-depth letter rule. Do not erase isolated responses. A model overlay, rank, tuner, gain, loss, mean or filter reuses existing evidence. Palette channels carry display colors, without independent spectral information. For display experiments, record the software and settings using the [PhotoCraft display protocol](photocraft.md) and apply matched changes to the front and back. Compare any apparent gain with the untouched channels.

## Give every reviewer enough context

Start with the whole permitted chart, boundaries, scale and adjacent lines. Inspect margins, intervening spaces and neighboring columns beyond detected peaks. Verify the dimensions the reviewer actually receives. If downsampled, add the largest lossless native sections the display supports, keeping the short axis intact where practical. A starting budget is 10 million pixels and 6,000 pixels per side. At 31.64 µm per pixel overlap by at least 512 pixels, about 16.2 mm. Preserve comparable physical context at other pitches. Recenter edge cases so both flanks are visible.

Match the bounds of written maps, alternate depths, backs and support. Record zero-based half-open bounds, scale, plane, orientation, transformations and hashes. Count shared observations once. Smaller details can clarify a stroke. [Reading a view by eye](reading.md) gives the order of work and a form for outlines. Display changes leave scoring apertures and CT scope unchanged. Save the first pass and score enlarged follow-ups separately. Distinguish screened, visually inspected, native-scale and unseen areas.

## Complete the language checks

Use the language tools and authorized corpus for each eligible row after fixing its optical evidence. Keep one sheet per batch, rows in reading order and the paired mirrored slots. Use the independently scored back as a control. Check individual rows and the joint sheet against papyri and broader Greek texts. If only a subset of the corpus was searched, name that scope. Exclude a suspected edition of the target from independent support. Mark missing searches pending.

For a batch, place the row objects in a JSON `rows` array with integer `line` values in page order. Use a prepared local passage index and a fresh output path. Omit `--fit` if the identical rows were already fitted.

```sh
python3 language/context.py "$out/rows.json" "$out/context" --fit --order --index "$index" --all
```

Check `plan.json` and the actual outputs. The local wrapper fits rows from three informative signs and starts individual order and passage checks at four. Report skipped tests as such. An unknown slot or gap does not contribute an informative sign. Keep any combined sheet result separate from the result for each row.

- Score real and shuffled rows using the same search choices. Use the corrected shuffle implementation that evaluates each shuffled arrangement on its **own** shares. Invalidate and recount older affected word-control totals. Record the number of trials, shuffles and corpus version.
- A letter-order chance ≤0.05 is a lead. A text parallel at chance ≤0.01 is a lead. Give the number of rows tested, rival hits and any short-row ambiguity. These are screening cutoffs. The front versus mirror and back margin in the protocol determines the word comparison.
- Return each suggested extension to the image with reverse, blank, shifted and mirrored controls. Preserve competing divisions and earlier retractions. Mark text resting on context as supplied. Failure of a search leaves the reading open.

## Check layout and replication

Use the local letter grid, spacing, margins and column order to choose the next inspection. Column starts roughly 62–77 mm apart and clear strips of 8–17 mm are guides only. Test other orientations and locations for possible titles. Layout alone cannot supply letters or continuity.

Keep open gaps unlettered. If a separately authorized repaired tracing arrives, mask the repaired area and repeat the test. Report any dependence on the fill. For replication, register by physical scan positions, measure separation across the patch and verify a genuinely different tracing start or slant. Freeze boxes, transforms, controls and pass criteria before seeing the second result. Reapply the full rule. Two renders on the same surface count once. A failed replication returns a letter to a lead. **Medium** requires the same letter on a distinct tracing, surrounding rows and coordinator review.

After the other gates pass, use a fresh authorized AI reviewer for an independent visual check. Provide only neutral, shuffled views and the question. Use matched context, dark strokes on light, a 5 mm scale bar and as many control views as candidates, including backs and reflections. Keep the answer key and proposed readings separate. The [blind pack](run-guards.md#a-blind-reader) makes such views and scores the answers.

For a whole view with unknown letters, have [two readers outline what they see and a third settle it](reading.md#two-readers-and-a-third).

> For each view independently, describe the strokes and their positions. List possible Greek capitals with shares out of 100 including a no-letter option. Which direction reads better, direct or mirrored? Record uncertainty. Avoid guessing words.

Lock responses before revealing the pairing. Compare agreement counts and denominators on candidates, backs and mirrors. Credit support only if candidates clearly outperform both controls. Record who actually read each view. If unavailable, record “second reader not run”. Record the human reviewer’s dated judgment alongside the automated scores.

## Record the decision and hand off

Use a private record for each eligible site with the following fields.

| Field | Record |
|---|---|
| Scope | Approved source and revision, coverage, native coordinates, orientation and inverse registration |
| First pass | Visible strokes, gaps, alternatives, grid and predeclared tests |
| Measurements | Both readers, depth agreement, shares and runner-up, matched controls, row spacing and strength, CT and layer checks |
| Language | Sign sequence, three scores and margin, best fits and rivals, weakest-sign test, chance values and trial counts |
| Decision | Highest supported level, AI confidence, holds, failures, unresolved tests, independent tracing and actual reviewers |
| Next step | Smallest observation that could decide the issue, outstanding work and where to resume |

Keep a dated log of changed decisions. Report failures and corrections as clearly as passes. For incomplete recovery, write “not recovered yet”, state the reviewed extent and identify the next discriminating test. Distinguish scientific decisions from technical delivery and release status.
