"""Load, audit, and convert tifxyz surface folders and check ASCII/binary PLY topology."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
from PIL import Image
import tifffile


def load_tifxyz(folder: Union[str, Path]) -> Tuple[np.ndarray, Dict, np.ndarray]:
    """Load a tifxyz folder as (zyx float64 [H, W, 3] with NaN invalid, meta dict, valid mask)."""
    root = Path(folder)
    meta_path = root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arrays = []
    for axis in ("z", "y", "x"):
        p = root / f"{axis}.tif"
        if not p.is_file():
            raise FileNotFoundError(f"Missing {axis}.tif in {root}")
        arrays.append(tifffile.imread(p).astype(np.float64))
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"Mismatched axis shapes in {root}: {shapes}")
    zyx = np.stack(arrays, axis=-1)
    valid = np.isfinite(zyx).all(axis=-1) & (zyx > 0).all(axis=-1)
    mask_path = root / "mask.png"
    if mask_path.is_file():
        m = np.array(Image.open(mask_path).convert("L"))
        if m.shape == valid.shape:
            valid &= m > 0
    out = np.where(valid[..., None], zyx, np.nan)
    return out, meta, valid


def audit_tifxyz(folder: Union[str, Path]) -> Dict:
    """Audit tifxyz geometry, validity mask consistency, bounding box, and local grid spacing."""
    root = Path(folder)
    zyx, meta, valid = load_tifxyz(root)
    n_total = int(valid.size)
    n_valid = int(valid.sum())
    report: Dict = {
        "folder": str(root),
        "shape_hw": [int(zyx.shape[0]), int(zyx.shape[1])],
        "cells_total": n_total,
        "cells_valid": n_valid,
        "valid_fraction": round(n_valid / max(n_total, 1), 6),
        "has_mask_png": (root / "mask.png").is_file(),
        "meta_scale": meta.get("scale"),
        "warnings": [],
    }
    mask_path = root / "mask.png"
    if mask_path.is_file():
        m = np.array(Image.open(mask_path).convert("L"))
        if m.shape != valid.shape:
            report["warnings"].append(f"mask.png shape {m.shape} != grid shape {valid.shape}")
    if n_valid == 0:
        report["warnings"].append("No valid surface cells")
        return report
    pts = zyx[valid]
    lo_zyx = pts.min(axis=0)
    hi_zyx = pts.max(axis=0)
    report["bbox_zyx"] = [lo_zyx.tolist(), hi_zyx.tolist()]
    steps = []
    for axis in (0, 1):
        diff = np.linalg.norm(np.diff(zyx, axis=axis), axis=-1)
        fin = diff[np.isfinite(diff)]
        if fin.size:
            steps.append(float(np.median(fin)))
    if steps:
        report["median_step_vox"] = round(float(np.median(steps)), 4)
        if max(steps) > 4.0 * max(min(steps), 1e-6):
            report["warnings"].append(f"Anisotropic grid step medians: {steps}")
    return report


def tifxyz_to_pos_npz(
    folder: Union[str, Path],
    out_npz: Union[str, Path],
    *,
    order: str = "zyx",
) -> Path:
    """Convert a tifxyz folder to a compact NPZ containing 'pos' [H, W, 3] and 'valid' [H, W].

    Use order='zyx' for scan-indexed helpers (e.g. CT sampling) or order='xyz' for
    legacy small-surface scripts expecting (x, y, z) coordinates.
    """
    if order not in ("zyx", "xyz"):
        raise ValueError(f"Unsupported coordinate order {order!r}")
    zyx, meta, valid = load_tifxyz(folder)
    pos = zyx if order == "zyx" else zyx[..., ::-1]
    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pos=pos.astype(np.float32),
        valid=valid,
        order=np.array(order),
        meta_json=np.array(json.dumps(meta)),
    )
    return out


def check_ply_topology(ply_path: Union[str, Path]) -> Dict:
    """Check ASCII PLY vertex/face counts, index bounds, degenerate faces, and edge valence."""
    path = Path(ply_path)
    raw = path.read_bytes()
    header_end = raw.find(b"end_header\n")
    if header_end < 0:
        header_end = raw.find(b"end_header\r\n")
        sep_len = len(b"end_header\r\n")
    else:
        sep_len = len(b"end_header\n")
    if header_end < 0:
        raise ValueError(f"Missing PLY end_header in {path}")
    header_lines = raw[:header_end].decode("ascii", errors="replace").splitlines()
    fmt = "unknown"
    n_verts = 0
    n_faces = 0
    current = None
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            current = parts[1]
            if current == "vertex":
                n_verts = int(parts[2])
            elif current == "face":
                n_faces = int(parts[2])
    report: Dict = {
        "path": str(path),
        "format": fmt,
        "vertices": n_verts,
        "faces": n_faces,
        "header_only": fmt != "ascii",
    }
    if fmt != "ascii":
        return report

    body_lines = [ln.strip() for ln in raw[header_end + sep_len :].decode("ascii").splitlines() if ln.strip()]
    if len(body_lines) < n_verts + n_faces:
        raise ValueError(f"Truncated ASCII PLY: expected {n_verts + n_faces} rows, got {len(body_lines)}")

    face_lines = body_lines[n_verts : n_verts + n_faces]
    edge_counts: Counter = Counter()
    bad_indices = 0
    degenerate = 0
    for ln in face_lines:
        vals = [int(v) for v in ln.split()]
        k = vals[0]
        idx = vals[1 : 1 + k]
        if len(idx) != k or any(v < 0 or v >= n_verts for v in idx):
            bad_indices += 1
            continue
        if len(set(idx)) < 3:
            degenerate += 1
            continue
        for i in range(k):
            a, b = idx[i], idx[(i + 1) % k]
            edge = (a, b) if a < b else (b, a)
            edge_counts[edge] += 1

    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)
    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    report.update(
        {
            "bad_index_faces": bad_indices,
            "degenerate_faces": degenerate,
            "boundary_edges": boundary_edges,
            "non_manifold_edges": non_manifold_edges,
            "is_manifold": (bad_indices == 0 and degenerate == 0 and non_manifold_edges == 0),
        }
    )
    return report
