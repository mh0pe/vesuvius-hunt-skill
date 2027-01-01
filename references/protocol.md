# From a sheet to a proposed reading

Use the [scope and review checks](review.md) before opening material. The evidence ladder is **mark → letter → grid → word → line → phrase**. Test row structure early to locate signs. Report each level separately, including any missing evidence below a promising higher-level lead.

These examples assume the skill root as working directory. Set shell variables to verified local inputs and a fresh private output directory `$out` outside the repository. Use a distinct prefix for each experiment. Use only trusted models, dictionaries, indexes and intermediate files. Some stages load Python pickles. The side, layer and raw CT programs require a [scan manifest](ct.md). They use a local mirror by default. Check permission and the full requested footprint before using them.

## 1. Check inputs, side and direction

Obtain the original maps, matching geometry, support and source attribution, scan revision and pitch. Verify registration on shared valid pixels. A complete native set has 20 distinct maps on the same grid.

- The native convention is `<scroll>__<sheet>__<reader>__<face>__<depth>.png`. V3 tags include `v3g`, `v3b`, `v3t4`. V5 tags include `v5r1g`, `v5r1b`. Select one documented variant of each reader. Check both `rev` and `fwd` at `-8 -4 +0 +4 +8` scan voxels.
- In these 8-bit maps, zero means unsupported. Decode supported intensity as `(value - 1) / 254`. For the four-voxel grid, `mm = 4 × voxel pitch in µm / 1000` gives millimetres per map pixel. Check the actual scale of other products.
- On conventional whole joined sheets and many project cuts, `rev` reads directly and `fwd` needs horizontal reflection. Prebuilt pieces and wide surfaces commonly reverse this convention. Gap-closed wide exports can also reverse depth signs. Establish the written face, reflection, depth sign and half-turn separately for each revision. Use geometric evidence and allowed orientation controls. Never propagate a filename-based flip across a collection.

For compatible small surfaces, the position grid is XYZ and the centreline is ZYX. The geometry directory for the side test contains `geo/`. Pass the exact geometry stem, including its manifest alias, as the surface argument.

```sh
python3 kit/side/sideraw.py "$out/side.csv" "$geometry" "$surface"
python3 kit/WAY-UP.py "$positions" "$centreline" "$winding"
```

Use a side difference in gap above 0.05 or in level fibres above 0.3, with no contradiction between them. Outside air can mimic a gap. Check that turn number decreases left to right on a joined sheet. In the usual small-piece convention with scan Z increasing downwards, winding −1 stays as stored and +1 rotates 180°. If unsettled, test both possibilities and record the ambiguity. A reading confined to an orientation excluded by geometry fails.

## 2. Establish continuous papyrus

Check each proposed row, word and title on the actual tracing. Use a local window of about 40 × 8 mm or smaller. Here `$bounds` is `x0,x1,y0,y1` in sheet mm and `$scan` identifies the matching authorized reconstruction.

```sh
python3 kit/layers/onelayer.py "$positions" "$scan" "$bounds" "$out/layer.png"
```

Inspect the six sections for a single band under the trace. Split a jump. Leave broken, pressed or doubtful intervals open unless continuity is resolved. Inspect `doubt` and `bridged` masks. Respect all contact holds even when the CT looks plausible. Check turn changes inside a chart before crossing columns. A fold close to a proposed letter needs a different tracing angle. Check for wrapping film at the rim.

## 3. Compare cutoffs and depths

Use the entire permitted sheet at a matched depth. Here `w3,w5` are written maps and `b3,b5` are registered backs. Supply `mirror` or `turn` to the display tool when indicated. Keep all attempts.

```sh
python3 kit/faint-ink/tune.py "$w3" "$w5" "$b3" "$b5" "out=$out" "name=$trial" "mm=$mm"
python3 kit/ladder/read-level/depthbal.py "$maps" "$scroll" "$mm" "$sheet"
```

Compare both readers ≥0.60 for a strict view, mean ≥0.50 for counting and shapes, mean ≥0.44 for scouting, and the sheet's back-derived threshold for faint runs. Choose from bare and reverse controls before interpreting the shapes. Exclude 0.30 and 0.15. Below 0.6 cm² use only the 0.50 and 0.44 views. Above 40 cm² a strong local back response can suppress the entire adaptive view. Fall back to 0.50 in that case. No cutoff alone establishes a sign.

The depth summary labels `rev` as front. Interpret its columns according to the actual face. Inspect zero with +4 and −4, then both extremes. If the back rises while the written face fades at either extreme, use the middle three depths on both faces for a **display** average. Keep all five individual depths for the formal letter test.

## 4. Level, inspect and test rows

Prepare lossless, consistently oriented copies for the layout view when needed. Keep an inverse transform. Set `$written_glob` and `$back_glob` to quoted patterns each matching only the selected maps. Check actual file counts and both reader tags. The layout program can silently reuse an available channel.

```sh
level=kit/ladder/read-level/readlevel.py
python3 "$level" lay "$out/view" --rev "$written_glob" --fwd "$back_glob" --mm "$mm" --window 0
python3 kit/letter-reader-kit/linespacing.py "$mm" "$w3" "$w5" "$b3" "$b5"
python3 kit/ladder/bent-rows/bestcut.py "$mm" "$w3" "$w5" "back=$b3,$b5" x0=0 x1=80
```

`--rev` always takes the written maps here. Advance the layout window by index in 60 mm steps. Use a registered fibre correction with `--bend` when available. For a visible line use `--line x0,y0,x1,y1` in mm of the input image instead of an inferred curve. Check against native views because straightening by inferred rows can invent alignments. **Before model naming, lock the strokes, possible signs, row direction, gaps, centres and alternatives seen by eye.** [Reading a view by eye](reading.md) says how, and how two readers and a third settle a view.

- Even rows require front chance ≤0.01, back chance >0.05 and spacing appropriate to this manuscript. Typical spacing is 5–6.6 mm.
- Test bent rows in windows ≤80 mm with 60 mm steps. Use 99 shuffles by default and repeat strengths 3.8–6.6 with `shuffles=240`. Require strength ≥5, a quiet matched back and plausible spacing. From 4 to below 5 report a lean. Below 4 leave open. The older threshold of 4 was withdrawn. The separate `kit/faint-ink/stepcut.py` scale gives a lead only at ≥4.
- Check tall strokes separately and compare column halves to reject fibre patterns. On pieces below about 10 cm², record a “row by eye” if three forms of like height align in both readers. Keep it distinct from a statistical pass.

## 5. Test letters, artifacts and scribal marks

```sh
python3 scripts/check_job.py "$out/job.json" --scroll "$scroll"
python3 kit/letters/letter_rule.py "$out/job.json" "$out/scores.json" --scroll "$scroll"
python3 kit/ladder/raw-check/rawcheck.py "$out/raw-job.json"
python3 kit/ladder/kit/signstep.py "$out/items.json" "$out/marks"
```

For the letter job, follow the header in `letter_rule.py`. Use original map templates with `{face}` and `{d}`, five signed depths, written and back labels, mm per pixel, reflection, half-turn, and stored pixel centres or boxes. Use the designated B2 fold for the target. Fold 0 covers 172, fold 1 covers 139, fold 2 covers 500P2 and 9B, and fold 3 covers the rest. The scorer checks the graph digest and rejects reader overrides. Read the top-level `status` for each sign. A `numerical_pass` still needs visual review. A `vetoed`, `open`, `upright_only` or `provisional` result cannot establish a letter. The `p` arrays for the written, mirror and back views follow the recorded 24-letter alphabet. Record the slot positions in millimetres before passing those weights to the [language checks](../language/README.md).

A **low AI letter proposal** needs all of the following.

1. The top mean share over ten written maps is ≥0.50 and ≥2 times the runner-up.
2. That letter leads separately on V3 and V5 and on at least three of five depths averaged across readers.
3. It holds on average (`holds_on_average` is true). The rule takes the best of 75 placements on each map, and the best of 75 finds letters on blank papyrus, too. A pass that vanishes in the average is a lead. See the [measured rates](run-guards.md#the-best-of-75-placements).
4. Both readers visibly support the essential strokes. List missing and conflicting strokes. A visual disagreement leaves the reading open.
5. Check the mirror and registered back. The same passing name on the back rejects the proposal. A symmetric sign cannot establish direction. Report Ι only as an upright.
6. Verify layer, support and raw CT (see [mesh protocol](mesh.md)). Any missing test stays explicit. A program pass with one reader, fewer depths or only enhanced imagery (see [PhotoCraft display protocol](photocraft.md)) is provisional.
7. **Known acceptance caveats:** on `PHerc. 841` blank-back controls, sharp models accepted `33/51 (65%)` under the canonical recipe and `15/51 (29%)` under Hecate (vs `4/60` and `1/60` on random noise). In fold-3 checks, the adapted reader kept `4/4` leading classes at fixed boxes while `3/4` changed on position re-search; rolled-papyrus CIs span zero. Report blank, back, mirror, and box-sensitivity checks alongside every lead. Count the noise of your own batch with the [null audit](run-guards.md#how-often-does-noise-pass).

For raw CT use a fresh `out` for each distinct job to avoid reusing `raw.npz`. Provide `scan` as the approved manifest alias, `pos`, `mm_per_px`, `maps` with `{q}` and `{d}`, `front_name`, `back_name`, and `letters` as a list of `[label,x0,y0,x1,y1]` in stored pixels. The optional `mm` pair limits X only. Inspect all six cuts beside the comparison to 600 reference sites. A `LOOK` flag directs inspection. Reopen if a lump, crack or void follows a required stroke in ≥4 cuts. Missing CT chunks leave the check incomplete.

For scribal marks use an array of items with `key, v3w, v5w, v3b, v5b, mm, mirror` and any support mask. Inspect both faces at 0.60, 0.50 and 0.44 on old and new maps, including wedges, stars and dashes beyond the detector. Level fibres look like level strokes, so test bars and dashes on the back turned by a quarter as well. A paragraph bar spans 2–10 mm between rows at their left edge, with a left margin and bare endpoints. Plausible placement gives low confidence. Medium requires surrounding rows plus another tracing or reader. Reserve high for an edition or two readers across two scans. A margin mark can orient the column.

## 6. Test words, lines and phrases

Retain short leads. Apply the complete language sequence to every informative run of at least three signs on continuous papyrus, including unresolved earlier rows. Start with the longest. Freeze signs left to right and separately in the mirror before consulting vocabulary. Work within a single sheet. For searches longer than 16 signs, split at a genuine bare interval.

```sh
python3 kit/ladder/read-level/readlevel.py read "$out/view" 4
python3 kit/ladder/read-level/readlevel.py word "$out/view" "$line" "$centres"
python3 kit/ladder/kit/fitrow.py "$out/row.json" "$out/fits.json"
```

The `4` specifies workers. This word comparison averages all four B2 folds. Keep its results separate from held-out letter scores. Use the zero-based line printed on the view and comma-separated X centres in that view's mm. Require scores for all three conditions. Compute the lead over the **better** of mirror and back.

| Signs | ≤4 | 5–6 | 7–8 | ≥9 |
|---|---:|---:|---:|---:|
| Minimum lead | 0.34 | 0.51 | 0.56 | 0.66 |

A lead reaching the threshold stands for this comparison. A smaller positive lead stays open. A tie or loss fails this trial. No result here establishes an individual letter or identifies the exact word.

Use `fitrow.py` with a named row, `slots` and `mirrored`. Each slot can carry X in mm plus shares `p`, ordered visual alternatives `letters`, or X alone for unknown. Use `{"gap":[0,2]}` for a supported interval with room for zero to two signs. Compare words, endings, beginnings and alternate divisions. Count near ties, give the top two rivals and repeat without the weakest sign.

Complete the letter-order and known-text tests described in [review.md](review.md). Write the line with confident optical readings plain, weak forms dotted or lowercase, estimated gaps as `[..]` and supplied text in brackets. Include adjacent lines in order. Propose a phrase only where the grammar connects the words along or across lines. Shared subject matter is insufficient. Return every extension to the original imagery.
