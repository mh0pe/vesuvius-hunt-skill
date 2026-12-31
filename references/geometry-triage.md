# Geometry and turn-triage protocol

Use [`scripts/geometry_triage.py`](../scripts/geometry_triage.py) alongside the [mesh, seam, and ownership protocol](mesh.md) and [review guide](review.md) to screen phase-unwrapping residues, polar layer coherence, spiral turn ordering, and surface/UV self-consistency before scoring proposed letters.

## Architecture & canonical packages

`scripts/geometry_triage.py` is intentionally a thin CLI wrapper so full min-cut and exact-rational solver implementations are not duplicated inside `vesuvius-hunt-skill`:

- **`unwrap` and `coherence`** delegate to `vesuvius_core.fields` in [`mh0pe/vesuvius-accelerators`](https://github.com/mh0pe/vesuvius-accelerators) (`vesuvius_core.fields.unwrap` and `vesuvius_core.fields.coherence`).
- **`turn-audit`** delegates to `turn_placement` in [`mh0pe/cut-and-rejoin`](https://github.com/mh0pe/cut-and-rejoin) (`turn_placement.ordered_turns`).
- **`mesh-qa`** delegates to `geometry_qa` in [`mh0pe/cut-and-rejoin`](https://github.com/mh0pe/cut-and-rejoin) (`geometry_qa.non_crossing`, `geometry_qa.winding_integrality`, and `geometry_qa.uv_injectivity`).
- **Standalone fallback:** When the external packages are not installed (or when `--fallback` / `HUNT_GEOMETRY_FORCE_FALLBACK=1` is set), the CLI uses a compact (~120-line) pure-NumPy fallback adapter (`backend: "numpy-fallback"`) for offline synthetic checks and quick preflight screening.

## CLI usage

```bash
python3 scripts/geometry_triage.py \
  --mode {unwrap,coherence,turn-audit,mesh-qa} \
  --input <path.{npy,npz,json}> \
  --json-out <report.json>
```

Add `--fallback` to force the built-in pure-NumPy adapter for parity comparisons against the external packages.

## Modes and input schemas

1. **`unwrap` — Phase residue and branch-cut reachability triage**
   - **Input:** `.npy` 2-D float wrapped phase `(H, W)`, or `.npz`/`.json` with `phase` `(H, W)` and optional plaquette `cost` `(H-1, W-1)`.
   - **Receipt fields:** `positive_residues`, `negative_residues`, `net_charge`, `reachable_fraction`, `winding_min`, `winding_max`, `winding_span`, and `backend`.
   - **Use:** High residue counts or drops in `reachable_fraction` mark tears or phase-vortex regions where winding assignment requires manual CT verification.

2. **`coherence` — Polar Gersztenkorn-Marfurt C3 eigenstructure coherence**
   - **Input:** `.npy` 2-D float polar array `(R, T)` (radius × periodic angle), or `.npz`/`.json` with `polar` plus optional odd window parameters `j_traces` (default `5`), `k_samples` (default `9`), and `low_coherence_threshold` (default `0.5`).
   - **Receipt fields:** `mean_coherence`, `median_coherence`, `min_coherence`, `mean_review_priority` (`1 - coherence`), and `low_coherence_fraction`.
   - **Use:** Prioritizes angular sectors with lateral layer discontinuities (`review_priority` near `1.0`) for raw CT inspection.

3. **`turn-audit` — Spiral turn ordering, shift alignment, and track-jump audit**
   - **Input:** `.npy` 2-D float turn-radius table `(K, C)` (`NaN` where absent), or `.npz`/`.json` with `outer` (alias `ref`/`surfaces`) plus optional `candidate` `(K, C)`, `path` `(C,)`, `start`, `end`, `tol` (default `12.0`), and `outside` (default `14.0`).
   - **Receipt fields:** `valid_fraction`, `supported_pairs`, `order_violations`, `median_pitch`, `line_alignment` (`shift`, `within`, `on_other`), and `track_audit` (`turn`, `judgeable`, `correct`, `jumps`).
   - **Use:** Flags turn-index swaps, skipped turns after a `360°` revolution (`correct: false`), or radial inversions (`order_violations > 0`).

4. **`mesh-qa` — Label-free surface non-crossing, winding integrality, and UV injectivity**
   - **Input:** `.npy` 2-D integer depth stack `surfaces` `(K, C)` (`-1` = abstained/absent), or `.npz`/`.json` containing `surfaces` (with optional `tolerance` and 3-D solver `cost` `(K, C, L)` + `delta_min`) and/or triangle chart `faces` `(F, 3)` + `uv` `(V, 2)` (with optional `area_tol`, `max_listed_pairs`).
   - **Receipt fields:** `non_crossing` (`violations`, `n_supported`, `abstentions`, `n_possible`, `coverage`, `violation_rate`), `winding_integrality`, and `uv_injectivity` (`n_triangles`, `n_flipped`, `n_degenerate`, `n_nonadjacent_overlapping_pairs`, `n_adjacent_overlapping_pairs`, `overlap_area_fraction`).
   - **Use:** Always read `violation_rate` alongside `coverage` and `abstentions` (`-1` columns are abstentions, never zero-violation confirmations). Non-zero `n_nonadjacent_overlapping_pairs` detects multi-turn UV self-overlap even when `n_flipped == 0`.
