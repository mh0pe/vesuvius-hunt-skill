# Mesh, seam, and ownership protocol

Use [`kit/mesh/`](../kit/mesh/) before interpreting any surface, multi-piece join, or layered TIFF export.

## Core checks

1. **Validate `tifxyz` and PLY meshes (`kit/mesh/tifxyz.py`).**
   - `audit_tifxyz(folder)` checks `z.tif`, `y.tif`, `x.tif` shapes, valid-cell fractions, `mask.png` shape agreement, bounding box, and grid step anisotropy.
   - `tifxyz_to_pos_npz(folder, out_npz, order="zyx"|"xyz")` converts a `tifxyz` folder into compact NPZ arrays. Note scan-indexed CT code expects `zyx`, whereas legacy small-surface scripts expect `xyz`.
   - `check_ply_topology(ply_path)` inspects PLY headers and (for ASCII PLY) checks index bounds, degenerate faces, boundary edges, and non-manifold edge valence (`> 2`).
   - **Caveat (VC3D OBJ round-trip):** exporting through OBJ and re-importing in VC3D has been observed to lose **2–5% of rim cells** on wide surfaces. Re-audit valid-cell counts after any mesh conversion.

2. **Verify orientation and depth signs.**
   - Gap-closed wide exports and prebuilt surfaces can reverse `rev`/`fwd` face labels and depth signs (`+4/-4`, `+8/-8`). Establish written face, reflection, half-turn, and depth sign independently for each revision using geometry and raw CT.

3. **Detect tile seams and protect ownership (`kit/mesh/seams_and_ownership.py`).**
   - `detect_tile_seams(image, tile=384, stride=192)` flags sharp intensity discontinuities along 192-pixel tile borders relative to interior lines.
   - `PlacementGuard` tracks contributor intervals and statuses (`direct`, `across_gaps`, `APART`, `uncertain`, `unjoined`). It refuses any row/word span that traverses a held gap/APART interval or blends multiple unjoined contributors without physical join confirmation.
   - `inspect_tiff_layers(tiff_input)` parses Adobe Photoshop `8BIMLayr` records inside TIFF tag `37724`, checking layer bounds, channel IDs, and 1-based visible layer indices before accepting any layered export.

4. **Measure adjacent surfaces and shared CT parentage (`kit/mesh/adjacent.py`).**
   - `project_between_grids(src_zyx, dst_zyx, max_dist_vox=4.0)` measures physical nearest-surface distance across candidate replications.
   - `shared_ct_chunk_fraction(zyx_a, zyx_b, chunk=64)` computes the Jaccard and min-overlap fractions of `64³` CT chunks shared by two surfaces so reviewers do not count repeat traces over the same CT volume as independent evidence.
