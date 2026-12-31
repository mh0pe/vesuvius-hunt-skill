"""Adjacent-surface projection and 64^3 CT chunk-overlap parentage helpers."""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.spatial import cKDTree


def _valid_points(zyx: np.ndarray) -> np.ndarray:
    arr = np.asarray(zyx, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("Expected (H, W, 3) or (N, 3) z, y, x coordinates")
    return arr[np.isfinite(arr).all(axis=1) & (arr > 0).all(axis=1)]


def project_between_grids(
    src_zyx: np.ndarray,
    dst_zyx: np.ndarray,
    *,
    max_dist_vox: float = 4.0,
) -> Dict[str, object]:
    """Match valid points from src_zyx onto nearest points in dst_zyx within max_dist_vox."""
    src_arr = np.asarray(src_zyx, dtype=np.float64)
    dst_pts = _valid_points(dst_zyx)
    if src_arr.ndim != 3 or src_arr.shape[-1] != 3:
        raise ValueError("src_zyx must have shape (H, W, 3)")
    h, w, _ = src_arr.shape
    flat = src_arr.reshape(-1, 3)
    src_valid = np.isfinite(flat).all(axis=1) & (flat > 0).all(axis=1)
    dists = np.full(h * w, np.nan, dtype=np.float64)
    matched = np.zeros(h * w, dtype=bool)
    if src_valid.any() and len(dst_pts):
        tree = cKDTree(dst_pts)
        d, _ = tree.query(flat[src_valid], k=1)
        dists[src_valid] = d
        matched[src_valid] = d <= float(max_dist_vox)
    md = dists[matched]
    return {
        "distances": dists.reshape(h, w),
        "matched_mask": matched.reshape(h, w),
        "src_valid_count": int(src_valid.sum()),
        "matched_count": int(matched.sum()),
        "matched_fraction": round(float(matched.sum() / max(src_valid.sum(), 1)), 6),
        "median_dist_vox": round(float(np.median(md)), 4) if md.size else None,
        "p90_dist_vox": round(float(np.percentile(md, 90)), 4) if md.size else None,
    }


def shared_ct_chunk_fraction(
    zyx_a: np.ndarray,
    zyx_b: np.ndarray,
    *,
    chunk: int = 64,
) -> Dict[str, object]:
    """Compute Jaccard and overlap fractions of 64^3 CT chunks touched by two surfaces."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    pts_a = _valid_points(zyx_a)
    pts_b = _valid_points(zyx_b)
    ca = {tuple(r) for r in np.unique(np.floor(pts_a / chunk).astype(np.int64), axis=0)} if len(pts_a) else set()
    cb = {tuple(r) for r in np.unique(np.floor(pts_b / chunk).astype(np.int64), axis=0)} if len(pts_b) else set()
    inter = len(ca & cb)
    union = len(ca | cb)
    denom_min = min(len(ca), len(cb))
    return {
        "chunk_size": int(chunk),
        "chunks_a": len(ca),
        "chunks_b": len(cb),
        "shared_chunks": inter,
        "jaccard": round(inter / max(union, 1), 6),
        "overlap_min_fraction": round(inter / max(denom_min, 1), 6),
    }
