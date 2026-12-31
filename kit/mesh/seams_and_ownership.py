"""Tile-seam detection, placement/gap ownership guards, and TIFF/PSD 8BIMLayr inspection."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import tifffile


def detect_tile_seams(
    image: np.ndarray,
    *,
    tile: int = 384,
    stride: int = 192,
) -> Dict[str, float]:
    """Compare absolute pixel jumps along stride-aligned tile borders against interior lines."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Expected 2D grayscale image")
    h, w = arr.shape
    dy = np.abs(np.diff(arr, axis=0))
    dx = np.abs(np.diff(arr, axis=1))

    y_borders = [y - 1 for y in range(stride, h, stride) if 1 <= y < h]
    x_borders = [x - 1 for x in range(stride, w, stride) if 1 <= x < w]
    y_mask = np.zeros(dy.shape[0], dtype=bool)
    x_mask = np.zeros(dx.shape[1], dtype=bool)
    for yb in y_borders:
        y_mask[yb] = True
    for xb in x_borders:
        x_mask[xb] = True

    b_vals = []
    i_vals = []
    if y_mask.any() and (~y_mask).any():
        b_vals.append(float(dy[y_mask].mean()))
        i_vals.append(float(dy[~y_mask].mean()))
    if x_mask.any() and (~x_mask).any():
        b_vals.append(float(dx[:, x_mask].mean()))
        i_vals.append(float(dx[:, ~x_mask].mean()))

    border_mean = float(np.mean(b_vals)) if b_vals else 0.0
    interior_mean = float(np.mean(i_vals)) if i_vals else 0.0
    ratio = border_mean / max(interior_mean, 1e-9) if interior_mean > 0 else (float("inf") if border_mean > 0 else 1.0)
    return {
        "tile": float(tile),
        "stride": float(stride),
        "border_jump_mean": round(border_mean, 4),
        "interior_jump_mean": round(interior_mean, 4),
        "seam_ratio": round(ratio, 4),
    }


class PlacementGuard:
    """Enforce non-traversal of across_gaps/APART intervals and keep contributor ownership explicit."""

    def __init__(self) -> None:
        self._spans: Dict[Tuple[int, int], Dict[str, object]] = {}

    def register(
        self,
        x0: int,
        x1: int,
        *,
        contributor: str,
        status: str = "direct",
    ) -> None:
        """Register a half-open horizontal interval [x0, x1) with ownership status."""
        if x1 <= x0:
            raise ValueError("Interval must have x1 > x0")
        allowed = {"direct", "across_gaps", "APART", "uncertain", "unjoined"}
        if status not in allowed:
            raise ValueError(f"Unknown status {status!r}; expected one of {sorted(allowed)}")
        self._spans[(int(x0), int(x1))] = {"contributor": contributor, "status": status}

    def check_span(self, x0: int, x1: int) -> Dict[str, object]:
        """Raise ValueError if [x0, x1) crosses a held gap/APART interval or blends contributors."""
        contributors: Set[str] = set()
        blocked: List[Tuple[Tuple[int, int], str]] = []
        for (a, b), info in self._spans.items():
            if max(a, x0) < min(b, x1):
                status = str(info["status"])
                if status in ("across_gaps", "APART", "uncertain"):
                    blocked.append(((a, b), status))
                else:
                    contributors.add(str(info["contributor"]))
        if blocked:
            raise ValueError(f"Span [{x0}, {x1}) crosses held/unconfirmed interval(s): {blocked}")
        if len(contributors) > 1:
            raise ValueError(
                f"Span [{x0}, {x1}) overlaps multiple unjoined contributors: {sorted(contributors)}"
            )
        return {
            "span": [int(x0), int(x1)],
            "contributors": sorted(contributors),
            "ok": True,
        }


def inspect_tiff_layers(tiff_input: Union[str, Path, bytes]) -> Dict[str, object]:
    """Parse PSD 8BIMLayr records from TIFF tag 37724 and report layer bounds and visibility.

    Matches the Adobe Photoshop Document Data Block layout verified in Reading 172 controls:
    header 'Adobe Photoshop Document Data Block\\x008BIMLayr', big-endian uint32 block size,
    signed int16 layer count, then per-layer bounds (top, left, bottom, right), channel count,
    channel records, and '8BIM' blend record with visibility flag bit 1 (0x02 = hidden).
    """
    if isinstance(tiff_input, (bytes, bytearray)):
        tag = bytes(tiff_input)
    else:
        with tifffile.TiffFile(str(tiff_input)) as tif:
            entry = tif.pages[0].tags.get(37724)
            if entry is None:
                raise ValueError(f"TIFF tag 37724 (ImageSourceData) not found in {tiff_input}")
            tag = bytes(entry.value)

    magic = b"Adobe Photoshop Document Data Block\x008BIMLayr"
    if not tag.startswith(magic):
        raise ValueError("Missing Adobe Photoshop 8BIMLayr header in tag 37724")
    if len(tag) < 50:
        raise ValueError("Truncated 8BIMLayr header")

    size, raw_count = struct.unpack_from(">Ih", tag, 44)
    n_layers = abs(raw_count)
    if 48 + size > len(tag):
        raise ValueError("8BIMLayr block size exceeds tag length")

    k = 50
    layers: List[Dict[str, object]] = []
    visible: List[int] = []
    payload = 0
    for idx in range(n_layers):
        top, left, bottom, right, n_ch = struct.unpack_from(">iiiiH", tag, k)
        k += 18
        ch_ids = []
        for _ in range(n_ch):
            ch_id, ch_len = struct.unpack_from(">hI", tag, k)
            ch_ids.append(ch_id)
            if ch_len < 2:
                raise ValueError(f"Invalid channel length {ch_len} in layer {idx + 1}")
            payload += ch_len
            k += 6
        if tag[k : k + 4] != b"8BIM":
            raise ValueError(f"Missing 8BIM signature in layer {idx + 1}")
        flags = tag[k + 10]
        is_visible = not bool(flags & 2)
        extra_len = struct.unpack_from(">I", tag, k + 12)[0]
        k += 16 + extra_len
        if is_visible:
            visible.append(idx + 1)
        layers.append(
            {
                "index": idx + 1,
                "bounds_tlbr": [top, left, bottom, right],
                "channels": ch_ids,
                "visible": is_visible,
            }
        )

    rem = 48 + size - k - payload
    if rem not in (0, 1):
        raise ValueError(f"Unexpected 8BIMLayr trailer length: {rem}")
    return {
        "layer_count": n_layers,
        "visible_layers": visible,
        "layers": layers,
    }
