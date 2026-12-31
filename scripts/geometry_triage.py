#!/usr/bin/env python3
"""Thin geometry and turn-triage CLI wrapper for Vesuvius Hunt.

Delegates to canonical external packages when importable:
  - ``vesuvius_core.fields`` (``mh0pe/vesuvius-accelerators``) for ``unwrap`` and ``coherence``
  - ``turn_placement`` (``mh0pe/cut-and-rejoin``) for ``turn-audit``
  - ``geometry_qa`` (``mh0pe/cut-and-rejoin``) for ``mesh-qa``

Falls back to a compact (~125-line) pure-NumPy adapter for standalone offline
execution without duplicating full min-cut or exact-rational solvers.
"""

from __future__ import annotations

import argparse
from collections import deque
import importlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

MODES = ("unwrap", "coherence", "turn-audit", "mesh-qa")
PRIMARY_KEY = {"unwrap": "phase", "coherence": "polar", "turn-audit": "outer", "mesh-qa": "surfaces"}
TWO_PI = 2.0 * np.pi


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _scalar(value: Any, default: Any) -> Any:
    if value is None:
        return default
    return value.item() if isinstance(value, np.ndarray) and value.ndim == 0 else value


def _import_optional(name: str, force_fallback: bool = False) -> Any | None:
    if force_fallback or os.environ.get("HUNT_GEOMETRY_FORCE_FALLBACK") == "1":
        return None
    if name in sys.modules:
        return sys.modules[name]
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _resolve_attr(pkg_name: str, sub_name: str, fn_name: str, force_fallback: bool) -> Any | None:
    sub = _import_optional(f"{pkg_name}.{sub_name}", force_fallback)
    if sub is not None and hasattr(sub, fn_name):
        return getattr(sub, fn_name)
    pkg = _import_optional(pkg_name, force_fallback)
    for obj in (getattr(pkg, sub_name, None), pkg) if pkg is not None else ():
        if obj is not None and hasattr(obj, fn_name):
            return getattr(obj, fn_name)
    return None


def load_payload(input_path: str | Path, mode: str) -> dict[str, Any]:
    """Load a ``.npy``, ``.npz``, or ``.json`` triage input payload."""
    _require(mode in MODES, f"Unsupported mode {mode!r}; expected one of {MODES}.")
    path = Path(input_path)
    _require(path.is_file(), f"Input file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return {PRIMARY_KEY[mode]: np.load(path, allow_pickle=False)}
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {k: archive[k] for k in archive.files}
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        _require(isinstance(obj, dict), "JSON triage input must be an object.")
        return obj
    raise ValueError(f"Unsupported input suffix {path.suffix!r}; expected .npy, .npz, or .json.")


# --- Compact pure-NumPy standalone fallback adapter (~125 lines) ---


def _wrap_phase(x: np.ndarray) -> np.ndarray:
    return np.pi - np.mod(np.pi - np.asarray(x, dtype=np.float64), TWO_PI)


def _fallback_unwrap(phase: np.ndarray, cost: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    h, w = phase.shape
    d_loop = (
        _wrap_phase(phase[:-1, 1:] - phase[:-1, :-1])
        + _wrap_phase(phase[1:, 1:] - phase[:-1, 1:])
        + _wrap_phase(phase[1:, :-1] - phase[1:, 1:])
        + _wrap_phase(phase[:-1, :-1] - phase[1:, :-1])
    )
    charges = np.round(d_loop / TWO_PI).astype(np.int64)
    hc, wc = charges.shape
    cuts = np.zeros((hc, wc), dtype=bool)
    pos = [tuple(map(int, p)) for p in np.argwhere(charges > 0)]
    neg = [tuple(map(int, p)) for p in np.argwhere(charges < 0)]
    avail = list(range(len(neg)))
    weights = np.ones((hc, wc), dtype=np.float64) if cost is None else np.asarray(cost, dtype=np.float64)[:hc, :wc]
    for pr, pc in pos:
        if not avail:
            break
        best = min(avail, key=lambda i: (abs(neg[i][0] - pr) + abs(neg[i][1] - pc)) * (0.5 * (weights[pr, pc] + weights[neg[i]]) + 1e-6))
        nr, nc = neg[best]
        steps = max(abs(nr - pr), abs(nc - pc), 1)
        cuts[np.rint(np.linspace(pr, nr, steps + 1)).astype(int), np.rint(np.linspace(pc, nc, steps + 1)).astype(int)] = True
        avail.remove(best)
    for lr, lc in pos[len(neg) :] + [neg[i] for i in avail]:
        tr, tc = min(((0, lc), (hc - 1, lc), (lr, 0), (lr, wc - 1)), key=lambda t: (abs(t[0] - lr) + abs(t[1] - lc), t))
        steps = max(abs(tr - lr), abs(tc - lc), 1)
        cuts[np.rint(np.linspace(lr, tr, steps + 1)).astype(int), np.rint(np.linspace(lc, tc, steps + 1)).astype(int)] = True
    phi = np.full((h, w), np.nan, dtype=np.float64)
    phi[0, 0] = phase[0, 0]
    queue: deque[tuple[int, int]] = deque([(0, 0)])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if nr < 0 or nc < 0 or nr >= h or nc >= w or np.isfinite(phi[nr, nc]):
                continue
            cc, rr = min(c, nc), min(r, nr)
            blocked = ((0 <= r - 1 < hc and cuts[r - 1, cc]) or (0 <= r < hc and cuts[r, cc])) if dr == 0 else ((0 <= c - 1 < wc and cuts[rr, c - 1]) or (0 <= c < wc and cuts[rr, c]))
            if not blocked:
                phi[nr, nc] = phi[r, c] + float(_wrap_phase(phase[nr, nc] - phase[r, c]))
                queue.append((nr, nc))
    return charges, phi


def _fallback_coherence(polar: np.ndarray, *, j_traces: int = 5, k_samples: int = 9) -> np.ndarray:
    r_n, t_n = polar.shape
    r_idx = np.clip(np.arange(r_n)[:, None] + np.arange(-(k_samples // 2), k_samples // 2 + 1)[None, :], 0, r_n - 1)
    t_idx = (np.arange(t_n)[:, None] + np.arange(-(j_traces // 2), j_traces // 2 + 1)[None, :]) % t_n
    win = polar[r_idx[:, None, None, :], t_idx[None, :, :, None]]
    centered = win - win.mean(axis=-1, keepdims=True)
    cov = np.einsum("rtjk,rtik->rtji", centered, centered)
    return np.linalg.eigvalsh(cov)[..., -1] / (np.trace(cov, axis1=-2, axis2=-1) + 1e-30)


def _fallback_turn_audit(outer: np.ndarray, candidate: np.ndarray, *, tol: float, outside: float, path: np.ndarray, start: float, end: float) -> tuple[dict[str, Any], dict[str, Any]]:
    k_n, cols = outer.shape
    has = np.isfinite(outer)
    denom = max(int(has.sum()), 1)
    best: tuple[int, float, np.ndarray] | None = None
    for shift in range(-2, 3):
        ks, js = np.arange(k_n), np.arange(k_n) + shift
        ok = (js >= 0) & (js < len(candidate))
        dist = np.full(outer.shape, np.inf)
        dist[ok] = np.abs(candidate[js[ok]] - outer[ks[ok]])
        dist = np.where(np.isfinite(dist), dist, np.inf)
        within = float(((dist <= tol) & has).sum() / denom)
        if best is None or within > best[1]:
            best = (shift, within, dist)
    assert best is not None
    s_best, w_best, d_best = best
    other = np.zeros(outer.shape, dtype=bool)
    for j in range(len(candidate)):
        for k in range(k_n):
            if j != k + s_best:
                other[k] |= np.isfinite(candidate[j]) & (np.abs(candidate[j] - outer[k]) <= tol) & ~(d_best[k] <= tol)
    line_res = {"shift": int(s_best), "within": w_best, "on_other": float((other & has).sum() / denom)}
    d0 = np.where(np.isfinite(outer[:, 0]), np.abs(outer[:, 0] - start), np.inf)
    r0 = int(d0.argmin()) if np.isfinite(start) and np.isfinite(d0).any() and d0.min() <= outside else -1
    if r0 < 0 or r0 + 1 >= k_n or not np.isfinite(outer[r0 + 1, 0]) or float(np.isfinite(outer[r0]).mean()) <= 0.9:
        return line_res, {"turn": r0, "judgeable": False}
    d_all = np.where(np.isfinite(outer), np.abs(outer - path[None, :]), np.inf)
    own = np.where(np.isfinite(path) & (d_all.min(axis=0) <= outside), d_all.argmin(axis=0), -2)
    min_run = max(1, int(np.ceil(5.0 * cols / 360.0)))
    labels: list[int] = []
    idx = 0
    while idx < cols:
        end_i = idx + 1
        while end_i < cols and own[end_i] == own[idx]:
            end_i += 1
        if (end_i - idx >= min_run or not labels) and (not labels or labels[-1] != int(own[idx])):
            labels.append(int(own[idx]))
        idx = end_i
    de = np.where(np.isfinite(outer[:, 0]), np.abs(outer[:, 0] - end), np.inf)
    end_turn = int(de.argmin()) if np.isfinite(end) and np.isfinite(de).any() and de.min() <= outside else -1
    near = (np.abs(path - outer[r0]) <= outside)[np.isfinite(outer[r0])]
    return line_res, {"turn": r0, "judgeable": True, "correct": bool(end_turn == r0 + 1), "share_on": float((own == r0).mean()), "share_near": float(near.mean()), "jumps": max(len(labels) - 1, 0), "end_turn": end_turn}


def _fallback_non_crossing(surfaces: np.ndarray, *, tolerance: float = 0.0) -> dict[str, Any]:
    k_n, cols = surfaces.shape
    n_pos = max(k_n - 1, 0) * cols
    if k_n < 2:
        return {"violations": 0, "n_supported": 0, "abstentions": n_pos, "n_possible": n_pos, "coverage": None, "violation_rate": None}
    present = (surfaces[:-1] >= 0) & (surfaces[1:] >= 0)
    n_sup, viol = int(present.sum()), int((present & ((surfaces[1:] - surfaces[:-1]) <= tolerance)).sum())
    return {"violations": viol, "n_supported": n_sup, "abstentions": n_pos - n_sup, "n_possible": n_pos, "coverage": (n_sup / n_pos) if n_pos > 0 else None, "violation_rate": (viol / n_sup) if n_sup > 0 else None}


def _fallback_winding_integrality(surfaces: np.ndarray, cost: np.ndarray, *, delta_min: int = 11) -> dict[str, Any]:
    k_n, cols = surfaces.shape
    n_pos, n_sup, viol = max(k_n - 1, 0) * cols, 0, 0
    for i in range(k_n - 1):
        for c in range(cols):
            lo, hi = int(surfaces[i, c]), int(surfaces[i + 1, c])
            if lo >= 0 and hi >= 0:
                n_sup += 1
                a, b = lo + delta_min, hi - delta_min
                if hi > lo and a <= b:
                    ref = max(float(cost[i, c, lo]), float(cost[i + 1, c, hi]))
                    viol += int(float(np.minimum(cost[i, c, a : b + 1], cost[i + 1, c, a : b + 1]).min()) <= ref)
    return {"violations": viol, "n_supported": n_sup, "abstentions": n_pos - n_sup, "n_possible": n_pos, "violation_rate": (viol / n_sup) if n_sup > 0 else None}


def _clip_tri_area(tri_a: np.ndarray, tri_b: np.ndarray) -> float:
    poly = [tri_a[0], tri_a[1], tri_a[2]]
    for k in range(3):
        a, b = tri_b[k], tri_b[(k + 1) % 3]
        nxt: list[np.ndarray] = []
        for m in range(len(poly)):
            s, e = poly[m - 1], poly[m]
            os_v = (b[0] - a[0]) * (s[1] - a[1]) - (b[1] - a[1]) * (s[0] - a[0])
            oe_v = (b[0] - a[0]) * (e[1] - a[1]) - (b[1] - a[1]) * (e[0] - a[0])
            if (os_v < 0.0 <= oe_v) or (oe_v < 0.0 <= os_v):
                nxt.append(s + (os_v / (os_v - oe_v)) * (e - s))
            if oe_v >= 0.0:
                nxt.append(e)
        poly = nxt
        if len(poly) < 3:
            return 0.0
    pts = np.asarray(poly, dtype=np.float64)
    return 0.5 * float(abs(np.sum(np.roll(pts[:, 0], 1) * pts[:, 1] - pts[:, 0] * np.roll(pts[:, 1], 1))))


def _fallback_uv_injectivity(faces: np.ndarray, uv: np.ndarray, *, area_tol: float = 0.0) -> dict[str, Any]:
    n_tri = int(faces.shape[0])
    if n_tri == 0:
        return {"available": False, "n_triangles": None, "n_flipped": None, "n_degenerate": None, "n_nonadjacent_overlapping_pairs": None, "n_adjacent_overlapping_pairs": None, "overlap_area_fraction": None, "total_uv_area": None}
    tris = uv[faces]
    twice = (tris[:, 1, 0] - tris[:, 0, 0]) * (tris[:, 2, 1] - tris[:, 0, 1]) - (tris[:, 1, 1] - tris[:, 0, 1]) * (tris[:, 2, 0] - tris[:, 0, 0])
    degen = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2]) | (np.abs(twice) <= 1e-15)
    flip = (twice < 0.0) & ~degen
    ccw = tris.copy()
    ccw[flip] = ccw[flip][:, [0, 2, 1], :]
    total_area = 0.5 * float(np.sum(np.abs(twice[~degen])))
    active = np.nonzero(~degen)[0].tolist()
    mins, maxs = ccw.min(axis=1), ccw.max(axis=1)
    non_adj, adj, overlap_sum = 0, 0, 0.0
    for pos_a, i in enumerate(active):
        fi = set(faces[i].tolist())
        for j in active[pos_a + 1 :]:
            if (maxs[i] <= mins[j]).any() or (maxs[j] <= mins[i]).any():
                continue
            area = _clip_tri_area(ccw[i], ccw[j])
            if area > area_tol:
                if fi & set(faces[j].tolist()):
                    adj += 1
                else:
                    non_adj += 1
                    overlap_sum += area
    return {"available": True, "n_triangles": n_tri, "n_flipped": int(flip.sum()), "n_degenerate": int(degen.sum()), "n_nonadjacent_overlapping_pairs": non_adj, "n_adjacent_overlapping_pairs": adj, "overlap_area_fraction": None if total_area == 0.0 else float(overlap_sum / total_area), "total_uv_area": total_area}


# --- Mode runners (delegate to canonical external packages when importable) ---


def run_unwrap(payload: dict[str, Any], *, force_fallback: bool = False) -> dict[str, Any]:
    _require("phase" in payload, "unwrap mode requires 'phase' array in input.")
    phase = np.asarray(payload["phase"], dtype=np.float64)
    _require(phase.ndim == 2 and phase.shape[0] >= 2 and phase.shape[1] >= 2, "phase must be 2-D with shape >= (2, 2).")
    _require(bool(np.isfinite(phase).all()), "phase values must be finite.")
    cost = np.asarray(payload["cost"], dtype=np.float64) if "cost" in payload and payload["cost"] is not None else None
    if cost is not None:
        _require(cost.ndim == 2 and cost.shape[0] >= phase.shape[0] - 1 and cost.shape[1] >= phase.shape[1] - 1 and bool(np.isfinite(cost).all()), "invalid cost array.")

    res_fn = _resolve_attr("vesuvius_core.fields", "unwrap", "residue_charges", force_fallback)
    unw_fn = _resolve_attr("vesuvius_core.fields", "unwrap", "unwrap_branch_cut", force_fallback)
    win_fn = _resolve_attr("vesuvius_core.fields", "unwrap", "winding_index", force_fallback)
    if res_fn is not None and unw_fn is not None:
        charges = np.asarray(res_fn(phase), dtype=np.int64)
        phi = np.asarray(unw_fn(phase, cost=cost), dtype=np.float64)
        backend = "vesuvius_core.fields"
    else:
        charges, phi = _fallback_unwrap(phase, cost=cost)
        backend = "numpy-fallback"

    finite = np.isfinite(phi)
    if bool(finite.any()):
        windings = np.asarray(win_fn(phi[finite]), dtype=np.int64) if (backend == "vesuvius_core.fields" and win_fn is not None) else np.round(phi[finite] / TWO_PI).astype(np.int64)
        w_min, w_max = int(windings.min()), int(windings.max())
        w_span = int(w_max - w_min)
    else:
        w_min, w_max, w_span = None, None, 0

    return {
        "mode": "unwrap",
        "backend": backend,
        "shape": [int(phase.shape[0]), int(phase.shape[1])],
        "positive_residues": int(np.count_nonzero(charges > 0)),
        "negative_residues": int(np.count_nonzero(charges < 0)),
        "net_charge": int(charges.sum()),
        "reachable_fraction": float(finite.mean()),
        "winding_min": w_min,
        "winding_max": w_max,
        "winding_span": w_span,
    }


def run_coherence(payload: dict[str, Any], *, force_fallback: bool = False) -> dict[str, Any]:
    _require("polar" in payload, "coherence mode requires 'polar' array in input.")
    polar = np.asarray(payload["polar"], dtype=np.float64)
    _require(polar.ndim == 2 and polar.shape[0] >= 2 and polar.shape[1] >= 2 and bool(np.isfinite(polar).all()), "polar must be finite 2-D >= (2, 2).")
    j_traces = int(_scalar(payload.get("j_traces"), 5))
    k_samples = int(_scalar(payload.get("k_samples"), 9))
    low_thresh = float(_scalar(payload.get("low_coherence_threshold"), 0.5))
    _require(j_traces >= 1 and j_traces % 2 == 1 and k_samples >= 1 and k_samples % 2 == 1, "j_traces and k_samples must be positive odd integers.")
    _require(0.0 <= low_thresh <= 1.0, "low_coherence_threshold must lie in [0, 1].")

    coh_fn = _resolve_attr("vesuvius_core.fields", "coherence", "coherence_maps", force_fallback)
    if coh_fn is not None:
        ratio = np.asarray(coh_fn(polar, j_traces=j_traces, k_samples=k_samples)["ratio"], dtype=np.float64)
        backend = "vesuvius_core.fields"
    else:
        ratio = _fallback_coherence(polar, j_traces=j_traces, k_samples=k_samples)
        backend = "numpy-fallback"

    return {
        "mode": "coherence",
        "backend": backend,
        "shape": [int(polar.shape[0]), int(polar.shape[1])],
        "j_traces": j_traces,
        "k_samples": k_samples,
        "mean_coherence": float(ratio.mean()),
        "median_coherence": float(np.median(ratio)),
        "min_coherence": float(ratio.min()),
        "mean_review_priority": float((1.0 - ratio).mean()),
        "low_coherence_fraction": float((ratio < low_thresh).mean()),
    }


def run_turn_audit(payload: dict[str, Any], *, force_fallback: bool = False) -> dict[str, Any]:
    raw_outer = payload.get("outer", payload.get("ref", payload.get("surfaces")))
    _require(raw_outer is not None, "turn-audit mode requires 'outer' (or 'ref'/'surfaces') 2-D array.")
    outer = np.asarray(raw_outer, dtype=np.float64)
    _require(outer.ndim == 2 and outer.shape[0] >= 1 and outer.shape[1] >= 2 and bool(np.isfinite(outer).any()), "outer must be finite 2-D (K, C).")
    candidate = np.asarray(payload["candidate"], dtype=np.float64) if "candidate" in payload else outer
    _require(candidate.ndim == 2 and candidate.shape[1] == outer.shape[1], "candidate must match outer column count.")
    tol = float(_scalar(payload.get("tol"), 12.0))
    outside = float(_scalar(payload.get("outside"), 14.0))
    _require(tol > 0.0 and outside > 0.0, "tol and outside must be positive.")

    path = np.asarray(payload["path"], dtype=np.float64) if "path" in payload else outer[0]
    _require(path.ndim == 1 and path.shape[0] == outer.shape[1], "path must have length C.")
    start = float(_scalar(payload.get("start"), path[0]))
    end = float(_scalar(payload.get("end"), outer[1, 0] if outer.shape[0] >= 2 else np.nan))

    line_fn = _resolve_attr("turn_placement", "ordered_turns", "line_error", force_fallback)
    judge_fn = _resolve_attr("turn_placement", "ordered_turns", "judge", force_fallback)
    if line_fn is not None and judge_fn is not None:
        raw_le = line_fn(outer, candidate, tol=tol)
        line_res = {"shift": int(raw_le["shift"]), "within": float(raw_le["within"]), "on_other": float(raw_le["on_other"])}
        raw_tr = judge_fn(outer, start, path, end, outside=outside)
        track_res = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in raw_tr.items()}
        backend = "turn_placement"
    else:
        line_res, track_res = _fallback_turn_audit(outer, candidate, tol=tol, outside=outside, path=path, start=start, end=end)
        backend = "numpy-fallback"

    if outer.shape[0] >= 2:
        diffs = outer[1:] - outer[:-1]
        both = np.isfinite(outer[1:]) & np.isfinite(outer[:-1])
        sup_pairs = int(both.sum())
        order_viol = int(np.count_nonzero(diffs[both] <= 0.0))
        med_pitch = float(np.median(diffs[both])) if sup_pairs > 0 else None
    else:
        sup_pairs, order_viol, med_pitch = 0, 0, None

    return {
        "mode": "turn-audit",
        "backend": backend,
        "shape": [int(outer.shape[0]), int(outer.shape[1])],
        "valid_fraction": float(np.isfinite(outer).mean()),
        "supported_pairs": sup_pairs,
        "order_violations": order_viol,
        "median_pitch": med_pitch,
        "line_alignment": line_res,
        "track_audit": track_res,
    }


def run_mesh_qa(payload: dict[str, Any], *, force_fallback: bool = False) -> dict[str, Any]:
    has_surfaces = "surfaces" in payload and payload["surfaces"] is not None
    has_uv = "faces" in payload and "uv" in payload and payload["faces"] is not None and payload["uv"] is not None
    _require(has_surfaces or has_uv, "mesh-qa mode requires 'surfaces' and/or ('faces', 'uv').")

    backends: set[str] = set()
    non_crossing_summary: dict[str, Any] | None = None
    winding_summary: dict[str, Any] | None = None
    uv_summary: dict[str, Any] | None = None

    if has_surfaces:
        surfaces = np.asarray(payload["surfaces"])
        _require(surfaces.ndim == 2 and np.issubdtype(surfaces.dtype, np.integer) and bool(np.all(surfaces >= -1)), "surfaces must be 2-D integer >= -1.")
        tolerance = float(_scalar(payload.get("tolerance"), 0.0))
        _require(np.isfinite(tolerance) and tolerance >= 0.0, "tolerance must be finite and >= 0.")

        nc_fn = _resolve_attr("geometry_qa", "non_crossing", "non_crossing_inputs", force_fallback)
        if nc_fn is not None:
            nc = nc_fn(surfaces, tolerance=tolerance)
            n_sup, viol = int(nc.n_supported), int(np.count_nonzero(nc.residual))
            non_crossing_summary = {"violations": viol, "n_supported": n_sup, "abstentions": int(nc.abstentions), "n_possible": int(nc.n_possible), "coverage": None if nc.coverage is None else float(nc.coverage), "violation_rate": (viol / n_sup) if n_sup > 0 else None}
            backends.add("geometry_qa")
        else:
            non_crossing_summary = _fallback_non_crossing(surfaces, tolerance=tolerance)
            backends.add("numpy-fallback")

        if "cost" in payload and payload["cost"] is not None:
            cost = np.asarray(payload["cost"], dtype=np.float64)
            delta_min = int(_scalar(payload.get("delta_min"), 11))
            _require(cost.ndim == 3 and cost.shape[:2] == surfaces.shape and cost.shape[2] > 0 and bool(np.isfinite(cost).all()) and delta_min >= 0, "invalid cost or delta_min.")
            _require(bool(np.all((surfaces == -1) | ((surfaces >= 0) & (surfaces < cost.shape[2])))), "surfaces depth out of cost bounds.")
            wi_fn = _resolve_attr("geometry_qa", "winding_integrality", "winding_integrality_inputs", force_fallback)
            if wi_fn is not None:
                wi = wi_fn(surfaces, cost, delta_min=delta_min)
                wi_sup, wi_viol = int(wi.n_supported), int(np.count_nonzero(wi.residual))
                winding_summary = {"violations": wi_viol, "n_supported": wi_sup, "abstentions": int(wi.abstentions), "n_possible": int(wi.n_possible), "violation_rate": (wi_viol / wi_sup) if wi_sup > 0 else None}
                backends.add("geometry_qa")
            else:
                winding_summary = _fallback_winding_integrality(surfaces, cost, delta_min=delta_min)
                backends.add("numpy-fallback")

    if has_uv:
        raw_faces = payload["faces"]
        faces = np.zeros((0, 3), dtype=np.int64) if isinstance(raw_faces, list) and len(raw_faces) == 0 else np.asarray(raw_faces)
        uv_raw = np.asarray(payload["uv"])
        _require(faces.ndim == 2 and faces.shape[1] == 3 and np.issubdtype(faces.dtype, np.integer), "faces must have integer shape (F, 3).")
        _require(uv_raw.ndim == 2 and uv_raw.shape[1] == 2 and (np.issubdtype(uv_raw.dtype, np.floating) or np.issubdtype(uv_raw.dtype, np.integer)), "uv must have real numeric shape (V, 2).")
        uv = uv_raw.astype(np.float64)
        _require(bool(np.isfinite(uv).all()), "uv coordinates must be finite.")
        if faces.shape[0] > 0:
            _require(bool((faces >= 0).all() and (faces < uv.shape[0]).all()), "face vertex index out of uv range.")
        area_tol = float(_scalar(payload.get("area_tol"), 0.0))
        max_pairs = int(_scalar(payload.get("max_listed_pairs"), 32))
        _require(np.isfinite(area_tol) and area_tol >= 0.0 and max_pairs >= 0, "area_tol and max_listed_pairs must be >= 0.")

        uv_fn = _resolve_attr("geometry_qa", "uv_injectivity", "uv_injectivity", force_fallback)
        if uv_fn is not None:
            res = uv_fn(faces, uv, area_tol=area_tol, max_listed_pairs=max_pairs)
            uv_summary = {
                "available": bool(res.available),
                "n_triangles": None if res.n_triangles is None else int(res.n_triangles),
                "n_flipped": None if res.n_flipped is None else int(res.n_flipped),
                "n_degenerate": None if res.n_degenerate is None else int(res.n_degenerate),
                "n_nonadjacent_overlapping_pairs": None if res.n_nonadjacent_overlapping_pairs is None else int(res.n_nonadjacent_overlapping_pairs),
                "n_adjacent_overlapping_pairs": None if res.n_adjacent_overlapping_pairs is None else int(res.n_adjacent_overlapping_pairs),
                "overlap_area_fraction": None if res.overlap_area_fraction is None else float(res.overlap_area_fraction),
                "total_uv_area": None if res.total_uv_area is None else float(res.total_uv_area),
            }
            backends.add("geometry_qa")
        else:
            uv_summary = _fallback_uv_injectivity(faces.astype(np.int64), uv, area_tol=area_tol)
            backends.add("numpy-fallback")

    backend_label = "geometry_qa" if backends == {"geometry_qa"} else ("numpy-fallback" if backends == {"numpy-fallback"} else "+".join(sorted(backends)))
    return {
        "mode": "mesh-qa",
        "backend": backend_label,
        "non_crossing": non_crossing_summary,
        "winding_integrality": winding_summary,
        "uv_injectivity": uv_summary,
    }


RUNNERS = {"unwrap": run_unwrap, "coherence": run_coherence, "turn-audit": run_turn_audit, "mesh-qa": run_mesh_qa}


def run_triage(mode: str, input_path: str | Path, json_out: str | Path, *, force_fallback: bool = False) -> dict[str, Any]:
    """Execute a geometry triage mode and write its JSON summary receipt."""
    payload = load_payload(input_path, mode)
    report = RUNNERS[mode](payload, force_fallback=force_fallback)
    out_path = Path(json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Geometry and turn-triage CLI wrapper for Vesuvius Hunt.")
    parser.add_argument("--mode", required=True, choices=MODES, help="Triage check to run.")
    parser.add_argument("--input", required=True, help="Path to .npy, .npz, or .json input fixture.")
    parser.add_argument("--json-out", required=True, help="Output path for the JSON triage summary.")
    parser.add_argument("--fallback", action="store_true", help="Force built-in pure-NumPy fallback adapter.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_triage(args.mode, args.input, args.json_out, force_fallback=args.fallback)
    print(f"[geometry_triage] mode={report['mode']} backend={report['backend']} json_out={args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
