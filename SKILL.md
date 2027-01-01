---
name: vesuvius-hunt
description: Use for the Herculaneum papyrus hunt protocol, reviewing authorized Vesuvius ink maps, checking proposed Greek letters, comparing front, mirror and back controls, fitting words, or testing rows and phrases against Greek corpora. Includes B2 fold selection, geometry checks, synthetic examples and evidence reporting, plus checks before and after large or rented runs, noise counts, blind review packs and lost-letter tables.
---

# Vesuvius hunt

Run commands from the skill root in the configured Python environment. Use a separate working directory for each scroll. Keep unpublished data outside the repository. Use synthetic data when demonstrating the software.

## Choose the entry point

- **Set up or test the tools.** Follow [installation and verification](README.md). The synthetic check needs no papyrus, cloud job or external reader. A local B2 snapshot is sufficient for the optional image check.
- **Review a sheet or megasheet.** Read [scope and review](references/review.md), the [mesh, seam, and ownership protocol](references/mesh.md), and the [geometry and turn-triage protocol](references/geometry-triage.md) first, including `PlacementGuard`, `8BIMLayr` visibility, [`scripts/geometry_triage.py`](scripts/geometry_triage.py) screening (`unwrap`, `coherence`, `turn-audit`, `mesh-qa`), joins, and missing support. Use the [PhotoCraft display protocol](references/photocraft.md) for matched inspection plates only. Then use [the measurement protocol](references/protocol.md). Keep geometry and measured support attached to every observation.
- **Read a view by eye.** Follow [reading a view by eye](references/reading.md): look before any model speaks, outline the strokes with their widths, and let a third reader settle where two differ ([`scripts/readings.py`](scripts/readings.py)).
- **Score specific marks.** Use the preflight and letter steps below after verifying the authorized footprint. Keep a full set of controls. Keep [`scripts/b2_adapters.py`](scripts/b2_adapters.py) outside the primary rule, and check fixed-box vs re-searched positions (in fold-3 checks, 4/4 held at fixed boxes while 3/4 changed on re-search).
- **Fit a word, test letter order or look for a parallel.** Start with the frozen rows, record every trial and follow [language checks](language/README.md) (optionally accelerated with `language/fast_search.c`). A passage match cannot establish a stroke.
- **Start a big run, rent a machine or judge what a pass is worth.** Follow [run guards and noise checks](references/run-guards.md). They check maps, cover and cost before the start, prove at the end that nothing is left running, count how often noise passes, test readings with a blind reader and find the step that lost a known letter.

## Start with the evidence

1. Confirm the active task, scope, permitted assets, prior exposure, test-only rules and pauses. Never seek out sealed keys or withheld positions. Use only inputs already screened for the complete footprint, including adjoining context and controls. If scope is unclear, continue with the synthetic checks only.
2. Review earlier observations when available. Identify the new evidence, existing decisions and pending duplicate work. Freeze expected outcomes, cutoffs, comparison set and extent before viewing labels. Record visual impressions before automated names.
3. Match the sheet revision and volume, confirm scale, written face, mirroring, turn, layer continuity and depth signs. Preserve uncertain joins. Inspect the entire permitted sheet plus large native overlapping sections and their backs. Use depth zero and retain depth variation. Zero-valued map support is missing data.
4. Check marks, align rows and test the row grid, then record letter distributions. Compare both readers, both faces, the mirror and all five depths. Inspect the underlying CT and scribal signs when the scope supports it. Only then assess words, lines and phrases.
5. Test serious candidates on an independent tracing and use a fresh reviewer with matched controls. Keep the first observations and alternatives. Report changes even when a candidate fails.

## Run a local letter job

Adapt [the template](examples/job.json) outside the checkout. Provide a scroll ID, the job file and an unused output path. Use `python` from the configured environment.

```sh
python scripts/check_job.py "$WORK/job.json" --scroll "$SCROLL"
python scripts/setup_models.py --check --fold "$FOLD"
python kit/letters/letter_rule.py "$WORK/job.json" "$WORK/scores.json" --scroll "$SCROLL"
```

Stop on a failed check. The preflight detects file and fold errors. It cannot establish that a surface stays on a layer or that the operator has clearance. For incomplete input, add `--provisional` to both the preflight and scoring commands. Mark those results provisional in every output, including a numerical pass.

Before a run over many places or on a rented machine, pass `python scripts/check_run.py before "$WORK/run.json"` as well. For every batch, score the mirror, back and shifted controls that `scripts/null_audit.py make` writes, and report how many of them pass beside your own count.

| Scroll | FOLD | B2 seed pair |
|---|---:|---|
| PHerc. 172 | 0 | 21, 31 |
| PHerc. 139 | 1 | 22, 32 |
| PHerc. 9B or 500P2 | 2 | 23, 33 |
| Other permitted manuscript inputs | 3 | 24, 34 |

This table routes inference. Verify actual training exclusions before claiming independence. A numerical pass requires the lead share to reach 0.50, double the runner-up, win on both readers and lead on at least three depths. The scorer takes the best of 75 placements, which finds letters on blank papyrus, too. So a proposal also needs `holds_on_average`. Without it, call it a lead. Confirm visible strokes on both readers. Reject a same-name back result. Keep mirror controls visible, and treat iota as an upright. The separate all-fold row comparison cannot establish a held-out result. Keep the optional adapters and the [fine-tuned B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-finetuned) outside the primary rule. Their shares mean something else.

## Report the evidence

Use [the handoff template](examples/handoff.md). Name the evidence tier reached, counts attempted, competing proposals, unresolved physical checks and weakest dependency. Separate visible signs from editorial completions. Keep every unconfirmed reading labeled as an AI proposal with confidence. Where recovery fails, say what was tested and what would resolve it. Preserve prior negatives and reviewer annotations. Keep data, locations, readings, model files and service credentials outside Git. Do not publish, message others or schedule new work unless separately authorized.
