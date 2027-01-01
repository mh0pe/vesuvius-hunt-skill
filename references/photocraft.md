# PhotoCraft display protocol

Use [`kit/photocraft/photocraft.py`](../kit/photocraft/photocraft.py) when creating high-contrast inspection plates of ink maps.

## Rules

1. **Display-only.** PhotoCraft transforms are strictly for visual inspection. Never pass LUT-adjusted images into letter classifiers, row tests, or quantitative ink ratios. Score untouched raw maps only.
2. **Matched controls.** Always apply the identical LUT (`curve` or `levels`) and parameters to both the written face and the registered back control. Record both in the same side-by-side plate via `make_paired_plate_and_receipt(...)`.
3. **Preserve the `0` support sentinel.** On Vesuvius 8-bit ink maps, `0` encodes *unsupported* (outside the surface or missing data), while valid ink spans `1..255`. Standard PhotoCraft `levels 64–192` maps values `1..64` to `0`, colliding with missing support. Always inspect `extract_support_mask(raw)` alongside any `levels` plate, or pass `preserve_support_sentinel=True` to clamp supported pixels mapped to `0` up to `1`.
4. **Pinned CLI & LUT parity.** The pinned PhotoCraft `0.24.6` CLI binary digest is:
   - SHA-256: `52b56b9ada552586711301e921ba45e5190b186b1c1097b86a9c98bb8e221755`
   - S-curve nodes: `[[0,0], [64,32], [128,128], [192,224], [255,255]]`
   - Levels window: `64–192`
   The exact 256-entry LUTs (`SCURVE_LUT`, `LEVELS_64_192_LUT`) are embedded in `kit/photocraft/photocraft.py` for offline deterministic replay without requiring the CLI binary.
5. **SHA-256 receipts.** Save the paired-plate CSV receipt beside every generated plate (raw SHA-256, transformed SHA-256, plate SHA-256, `raw_zero_px`, `out_zero_px`, mode, and sentinel flag).

## Tuning for faint ink

1. **Tune the patch in front of you.** One setting for a whole sheet loses faint strokes in its dark parts. Shift the levels until the faint strokes stand out, then put the same values over the back. If strokes appear there too, the setting makes them.
2. **Fade, don't cut.** A hard black point throws faint ink away for good. A stroke ends about half way down from its own height to the papyrus around it, not at one gray value for the whole sheet. Leave ghosts in the plate as ghosts.
3. **Keep the readers and depths apart.** In an average, a stroke that only one reader sees at one depth fades. Look at each map by itself, or use a color for each, and don't judge ink on an average.
4. **Distrust toning, band and line filters.** They can draw letters on blank papyrus. Count on the back before you use one.
5. **Write the setting down** with the reading. [Outlines](reading.md#outline-the-strokes) belong over the untouched map as well as the tuned one.

## Quick usage

```python
from kit.photocraft import make_paired_plate_and_receipt

receipt = make_paired_plate_and_receipt(
    written_map="written_d0.png",
    back_map="back_d0.png",
    out_plate_png="plate_curve.png",
    out_receipt_csv="plate_curve_receipt.csv",
    mode="curve",
    preserve_support_sentinel=True,
)
```

For direct CLI execution, `run_photocraft_cli(cli_path, input_png, output_png, mode="curve")` verifies the binary SHA-256 before invoking it.
