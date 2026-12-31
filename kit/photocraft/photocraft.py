"""Deterministic PhotoCraft 0.24.6 display LUTs, CLI guard, and paired-plate receipt helper.

Display transforms are strictly for human/visual inspection. Quantitative ink and letter
scoring must always run on untouched raw maps.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
from PIL import Image

PHOTOCRAFT_CLI_SHA256 = "52b56b9ada552586711301e921ba45e5190b186b1c1097b86a9c98bb8e221755"
SCURVE_NODES: Tuple[Tuple[int, int], ...] = ((0, 0), (64, 32), (128, 128), (192, 224), (255, 255))

# Exact 256-entry LUTs recorded from PhotoCraft CLI 0.24.6 (lut.csv).
LEVELS_64_192_LUT = np.asarray([
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
    64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126,
    128, 129, 131, 133, 135, 137, 139, 141, 143, 145, 147, 149, 151, 153, 155, 157,
    159, 161, 163, 165, 167, 169, 171, 173, 175, 177, 179, 181, 183, 185, 187, 189,
    191, 193, 195, 197, 199, 201, 203, 205, 207, 209, 211, 213, 215, 217, 219, 221,
    223, 225, 227, 229, 231, 233, 235, 237, 239, 241, 243, 245, 247, 249, 251, 253,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
], dtype=np.uint8)

SCURVE_LUT = np.asarray([
    0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4,
    4, 5, 5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 8, 9, 9, 10,
    10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 16, 16, 17, 17, 18,
    19, 19, 20, 21, 22, 22, 23, 24, 25, 26, 26, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 46, 47, 48, 49,
    51, 52, 53, 55, 56, 58, 59, 60, 62, 63, 65, 66, 68, 69, 71, 72,
    74, 76, 77, 79, 80, 82, 84, 85, 87, 88, 90, 92, 93, 95, 97, 99,
    100, 102, 104, 105, 107, 109, 111, 112, 114, 116, 118, 119, 121, 123, 124, 126,
    128, 130, 132, 133, 135, 137, 139, 140, 142, 144, 145, 147, 149, 151, 152, 154,
    156, 157, 159, 161, 163, 164, 166, 168, 169, 171, 172, 174, 176, 177, 179, 181,
    182, 184, 185, 187, 188, 190, 191, 193, 194, 196, 197, 198, 200, 201, 203, 204,
    205, 207, 208, 209, 210, 212, 213, 214, 215, 216, 218, 219, 220, 221, 222, 223,
    224, 225, 226, 227, 228, 229, 230, 230, 231, 232, 233, 234, 234, 235, 236, 236,
    237, 238, 238, 239, 240, 240, 241, 241, 242, 242, 243, 243, 244, 244, 245, 245,
    246, 246, 246, 247, 247, 248, 248, 248, 249, 249, 249, 250, 250, 250, 251, 251,
    251, 251, 252, 252, 252, 253, 253, 253, 253, 254, 254, 254, 254, 255, 255, 255,
], dtype=np.uint8)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_support_mask(img: np.ndarray) -> np.ndarray:
    """Return boolean support mask for Vesuvius 8-bit maps (0 = unsupported)."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        raise ValueError("Expected uint8 map")
    return arr > 0


def apply_photocraft_lut(
    img: np.ndarray,
    mode: str = "curve",
    *,
    preserve_support_sentinel: bool = False,
) -> np.ndarray:
    """Apply the exact PhotoCraft 0.24.6 display LUT ('curve' or 'levels') to a uint8 array.

    When preserve_support_sentinel=True, supported input pixels (> 0) that would map to 0
    (for example values 1..64 under 'levels') are clamped to 1 so 0 remains strictly
    reserved for unsupported pixels.
    """
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        raise ValueError("PhotoCraft LUT expects uint8 input")
    if mode == "curve":
        lut = SCURVE_LUT
    elif mode == "levels":
        lut = LEVELS_64_192_LUT
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'curve' or 'levels'")
    out = lut[arr].copy()
    if preserve_support_sentinel:
        out[(arr > 0) & (out == 0)] = 1
    return out


def run_photocraft_cli(
    cli_path: Union[str, Path],
    input_png: Union[str, Path],
    output_png: Union[str, Path],
    mode: str = "curve",
    *,
    expected_sha256: str = PHOTOCRAFT_CLI_SHA256,
) -> Path:
    """Verify the PhotoCraft CLI binary SHA-256 and execute the pinned transform."""
    cli = Path(cli_path)
    if not cli.is_file():
        raise FileNotFoundError(f"PhotoCraft CLI not found: {cli}")
    actual = _sha256_file(cli)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(
            f"PhotoCraft CLI SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    inp, out = Path(input_png), Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    if mode == "curve":
        nodes = ",".join(f"{x}:{y}" for x, y in SCURVE_NODES)
        cmd = [str(cli), str(inp), "--curves", nodes, "-o", str(out)]
    elif mode == "levels":
        cmd = [str(cli), str(inp), "--levels", "64,1.0,192", "-o", str(out)]
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'curve' or 'levels'")
    subprocess.run(cmd, check=True)
    return out


def make_paired_plate_and_receipt(
    written_map: Union[str, Path, np.ndarray],
    back_map: Union[str, Path, np.ndarray],
    out_plate_png: Union[str, Path],
    out_receipt_csv: Union[str, Path],
    *,
    mode: str = "curve",
    preserve_support_sentinel: bool = False,
) -> List[Dict[str, str]]:
    """Build a side-by-side matched front/back PhotoCraft plate and SHA-256 CSV receipt."""
    def _load(x, label):
        if isinstance(x, (str, Path)):
            p = Path(x)
            arr = np.array(Image.open(p).convert("L"), dtype=np.uint8)
            return arr, str(p), _sha256_file(p)
        arr = np.asarray(x, dtype=np.uint8)
        return arr, label, _sha256_bytes(arr.tobytes())

    w_arr, w_src, w_sha = _load(written_map, "written_array")
    b_arr, b_src, b_sha = _load(back_map, "back_array")
    if w_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: written {w_arr.shape} vs back {b_arr.shape}")

    w_out = apply_photocraft_lut(w_arr, mode=mode, preserve_support_sentinel=preserve_support_sentinel)
    b_out = apply_photocraft_lut(b_arr, mode=mode, preserve_support_sentinel=preserve_support_sentinel)

    gap = np.full((w_arr.shape[0], 8), 255, dtype=np.uint8)
    plate = np.concatenate([w_out, gap, b_out], axis=1)
    plate_path = Path(out_plate_png)
    plate_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(plate, mode="L").save(plate_path)

    rows = [
        {
            "role": "written",
            "source": w_src,
            "mode": mode,
            "preserve_support_sentinel": str(preserve_support_sentinel),
            "raw_sha256": w_sha,
            "transformed_sha256": _sha256_bytes(w_out.tobytes()),
            "plate_sha256": _sha256_file(plate_path),
            "raw_zero_px": str(int((w_arr == 0).sum())),
            "out_zero_px": str(int((w_out == 0).sum())),
        },
        {
            "role": "back",
            "source": b_src,
            "mode": mode,
            "preserve_support_sentinel": str(preserve_support_sentinel),
            "raw_sha256": b_sha,
            "transformed_sha256": _sha256_bytes(b_out.tobytes()),
            "plate_sha256": _sha256_file(plate_path),
            "raw_zero_px": str(int((b_arr == 0).sum())),
            "out_zero_px": str(int((b_out == 0).sum())),
        },
    ]
    rec_path = Path(out_receipt_csv)
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    with rec_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows
