"""Scroll-agnostic multi-reader evidence fusion, contrast metrics, and SVG stroke export.

All helpers keep missing or unsupported samples as ``NaN`` so unmapped regions
never silently dilute or erase observed ink evidence. Uses pure NumPy, SciPy,
and the Python standard library.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage


def auto_level_layer(
    arr: np.ndarray,
    mask: np.ndarray | None = None,
    clip_quantile: float = 0.995,
) -> np.ndarray:
    """Auto-level one layer relative to its own papyrus median baseline.

    Maps the median of valid pixels to ``0.0`` and ``clip_quantile`` to ``1.0``.
    Values above the upper quantile are capped at ``1.0`` while faint values
    below the median remain negative instead of being clipped away. Non-finite
    entries, zeros (missing-support sentinel), and masked-out positions remain
    ``NaN``.

    Parameters
    ----------
    arr:
        Input 2D or ND layer array.
    mask:
        Optional boolean support mask with the same shape as ``arr``.
    clip_quantile:
        Upper quantile in ``(0, 1]`` mapped to ``1.0``.

    Returns
    -------
    np.ndarray
        ``float32`` leveled array matching ``arr.shape``.
    """
    if not (0.0 < clip_quantile <= 1.0) or not math.isfinite(clip_quantile):
        raise ValueError("clip_quantile must be finite and in (0, 1]")

    data = np.asarray(arr, dtype=np.float32)
    valid = np.isfinite(data) & (data != 0.0)
    if mask is not None:
        support = np.asarray(mask, dtype=bool)
        if support.shape != data.shape:
            raise ValueError(
                f"mask shape {support.shape} does not match arr shape {data.shape}"
            )
        valid &= support

    out = np.full(data.shape, np.nan, dtype=np.float32)
    if not valid.any():
        return out

    sample = data[valid]
    baseline = float(np.median(sample))
    upper = float(np.quantile(sample, clip_quantile))
    span = upper - baseline
    if span <= 0.0:
        out[valid] = 0.0
        return out

    leveled = (sample - baseline) / span
    out[valid] = np.minimum(leveled, 1.0).astype(np.float32)
    return out


def _stack_layers(layers: Sequence[np.ndarray], dtype: np.dtype[Any] | type) -> np.ndarray:
    """Validate and stack a non-empty sequence of matching-shape layer arrays."""
    seq = list(layers)
    if not seq:
        raise ValueError("layers must not be empty")
    arrays = [np.asarray(item, dtype=dtype) for item in seq]
    ref_shape = arrays[0].shape
    for idx, item in enumerate(arrays[1:], start=1):
        if item.shape != ref_shape:
            raise ValueError(
                f"layer {idx} shape {item.shape} does not match layer 0 shape {ref_shape}"
            )
    return np.stack(arrays, axis=0)


def sum_log_odds(
    layers: Sequence[np.ndarray],
    medians: Sequence[float] | None = None,
    eps: float = 0.02,
) -> np.ndarray:
    """Fuse multi-reader or multi-depth probability maps via additive log-odds.

    Each layer is centered on its own papyrus baseline median before summing:
    ``sum_i (logit(clip(p_i)) - logit(clip(m_i)))``. Neutral papyrus contributes
    ``0.0`` and missing (``NaN``) entries in individual layers do not erase
    observations from other layers. Positions missing in all layers remain
    ``NaN``.

    Parameters
    ----------
    layers:
        Non-empty sequence of matching-shape probability arrays in ``[0, 1]``.
    medians:
        Optional per-layer papyrus baseline medians. When omitted, each layer's
        median is computed over its finite pixels.
    eps:
        Probability clipping margin in ``(0, 0.5)`` preventing infinite logits.

    Returns
    -------
    np.ndarray
        ``float32`` additive log-odds evidence map.
    """
    if not (0.0 < eps < 0.5) or not math.isfinite(eps):
        raise ValueError("eps must be finite and in (0, 0.5)")

    stack = _stack_layers(layers, np.float64)
    n_layers = stack.shape[0]
    if medians is not None and len(medians) != n_layers:
        raise ValueError(
            f"medians length {len(medians)} does not match {n_layers} layers"
        )

    total = np.zeros(stack.shape[1:], dtype=np.float64)
    seen = np.zeros(stack.shape[1:], dtype=bool)
    hi = 1.0 - eps

    for idx in range(n_layers):
        layer = stack[idx]
        ok = np.isfinite(layer)
        if not ok.any():
            continue
        if medians is None:
            med_val = float(np.median(layer[ok]))
        else:
            med_val = float(medians[idx])
            if not math.isfinite(med_val):
                raise ValueError(f"medians[{idx}] must be finite")
        med_c = min(max(med_val, eps), hi)
        base_logit = math.log(med_c / (1.0 - med_c))

        p_safe = np.clip(np.where(ok, layer, med_c), eps, hi)
        delta = np.log(p_safe / (1.0 - p_safe)) - base_logit
        total += np.where(ok, delta, 0.0)
        seen |= ok

    return np.where(seen, total, np.nan).astype(np.float32)


def strongest_plate(layers: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute elementwise strongest evidence view and peak-source attribution.

    Parameters
    ----------
    layers:
        Non-empty sequence of matching-shape normalized evidence arrays.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(max_plate, reader_argmax)`` where ``max_plate`` is ``float32``
        (``NaN`` where all layers are non-finite) and ``reader_argmax`` is
        ``int32`` holding the lowest layer index achieving the maximum (``-1``
        where all layers are non-finite).
    """
    stack = _stack_layers(layers, np.float32)
    finite = np.isfinite(stack)
    valid_any = np.any(finite, axis=0)
    safe = np.where(finite, stack, -np.inf)

    reader_argmax = np.argmax(safe, axis=0).astype(np.int32)
    max_plate = np.take_along_axis(safe, reader_argmax[None, ...], axis=0)[0].astype(
        np.float32
    )
    max_plate = np.where(valid_any, max_plate, np.nan).astype(np.float32)
    reader_argmax = np.where(valid_any, reader_argmax, -1).astype(np.int32)
    return max_plate, reader_argmax


def relative_stroke_mask(
    score_map: np.ndarray,
    baseline: float = 0.0,
    frac: float = 0.5,
    min_height: float = 0.05,
) -> np.ndarray:
    """Threshold strokes per connected component at a fraction of local peak height.

    Each connected component above ``baseline + min_height`` is thresholded at
    ``max(min_height, frac * component_peak)`` above ``baseline``, trimming
    strong-stroke halos while preserving faint isolated ghost strokes that a
    global threshold would erase.

    Parameters
    ----------
    score_map:
        2D or ND evidence score array.
    baseline:
        Papyrus baseline value subtracted before measuring component height.
    frac:
        Fraction of each component's peak height retained, in ``(0, 1]``.
    min_height:
        Strict positive noise floor above ``baseline``.

    Returns
    -------
    np.ndarray
        Boolean mask matching ``score_map.shape``.
    """
    if not (0.0 < frac <= 1.0) or not math.isfinite(frac):
        raise ValueError("frac must be finite and in (0, 1]")
    if min_height <= 0.0 or not math.isfinite(min_height):
        raise ValueError("min_height must be finite and positive")

    scores = np.asarray(score_map, dtype=np.float32)
    height = scores - float(baseline)
    cand = np.isfinite(height) & (height >= float(min_height))
    if not cand.any():
        return np.zeros(scores.shape, dtype=bool)

    structure = np.ones((3,) * scores.ndim, dtype=bool)
    labeled, n_comp = ndimage.label(cand, structure=structure)
    comp_ids = np.arange(1, n_comp + 1)
    peaks = np.asarray(
        ndimage.maximum(height, labels=labeled, index=comp_ids), dtype=np.float32
    )
    thresholds = np.empty(n_comp + 1, dtype=np.float32)
    thresholds[0] = np.inf
    thresholds[1:] = np.maximum(float(min_height), float(frac) * peaks)
    return cand & (height >= thresholds[labeled])


def contrast_and_ghost_metrics(
    plate: np.ndarray,
    written_mask: np.ndarray,
    clear_mask: np.ndarray,
    ghost_mask: np.ndarray,
    blank_plate: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Measure clear-ink retention, ghost retention, and blank control ratio.

    All rates are evaluated on the matched finite support shared by ``plate``,
    ``blank_plate``, and ``written_mask``.

    Parameters
    ----------
    plate:
        Written-face evidence plate (continuous or binary).
    written_mask:
        Boolean valid-support footprint for the written region.
    clear_mask:
        Boolean mask marking reference clear-ink pixels.
    ghost_mask:
        Boolean mask marking reference faint/ghost-ink pixels.
    blank_plate:
        Control plate (opposite face or blank papyrus) matching ``plate.shape``.
    threshold:
        Cutoff defining a lit pixel (``>= threshold``).

    Returns
    -------
    dict[str, float]
        Summary containing ``clear_retention``, ``ghost_retention``,
        ``written_lit_fraction``, ``blank_lit_fraction``,
        ``written_vs_blank_ratio``, ``matched_pixels``, ``clear_pixels``, and
        ``ghost_pixels``.
    """
    w_plate = np.asarray(plate, dtype=np.float64)
    b_plate = np.asarray(blank_plate, dtype=np.float64)
    w_mask = np.asarray(written_mask, dtype=bool)
    c_mask = np.asarray(clear_mask, dtype=bool)
    g_mask = np.asarray(ghost_mask, dtype=bool)

    ref_shape = w_plate.shape
    for name, arr in (
        ("written_mask", w_mask),
        ("clear_mask", c_mask),
        ("ghost_mask", g_mask),
        ("blank_plate", b_plate),
    ):
        if arr.shape != ref_shape:
            raise ValueError(f"{name} shape {arr.shape} does not match plate shape {ref_shape}")

    matched = w_mask & np.isfinite(w_plate) & np.isfinite(b_plate)
    clear_ok = matched & c_mask
    ghost_ok = matched & g_mask

    n_matched = int(matched.sum())
    n_clear = int(clear_ok.sum())
    n_ghost = int(ghost_ok.sum())

    w_lit = w_plate >= threshold
    b_lit = b_plate >= threshold

    clear_ret = float(w_lit[clear_ok].mean()) if n_clear > 0 else float("nan")
    ghost_ret = float(w_lit[ghost_ok].mean()) if n_ghost > 0 else float("nan")
    w_frac = float(w_lit[matched].mean()) if n_matched > 0 else float("nan")
    b_frac = float(b_lit[matched].mean()) if n_matched > 0 else float("nan")

    if n_matched == 0 or (w_frac == 0.0 and b_frac == 0.0):
        ratio = float("nan")
    elif b_frac == 0.0:
        ratio = math.inf
    else:
        ratio = w_frac / b_frac

    return {
        "clear_retention": clear_ret,
        "ghost_retention": ghost_ret,
        "written_lit_fraction": w_frac,
        "blank_lit_fraction": b_frac,
        "written_vs_blank_ratio": ratio,
        "matched_pixels": float(n_matched),
        "clear_pixels": float(n_clear),
        "ghost_pixels": float(n_ghost),
    }


def _confidence_color(confidence: float, kind: str) -> str:
    """Map stroke kind and confidence in ``[0, 1]`` to a hex SVG fill color."""
    c = min(max(float(confidence), 0.0), 1.0)
    if kind.lower() == "ghost":
        # Pale slate-blue to saturated teal-blue for faint ghost strokes.
        r = int(round(190 - 145 * c))
        g = int(round(205 - 95 * c))
        b = int(round(220 - 30 * c))
    else:
        # Warm amber to deep charcoal-espresso for primary ink strokes.
        r = int(round(215 - 190 * c))
        g = int(round(145 - 125 * c))
        b = int(round(55 - 35 * c))
    return f"#{r:02x}{g:02x}{b:02x}"


def _point_normals(pts: np.ndarray) -> np.ndarray:
    """Compute unit perpendicular normals along a 2D polyline."""
    n = len(pts)
    tangents = np.zeros_like(pts, dtype=np.float64)
    if n == 2:
        tangents[:] = pts[1] - pts[0]
    else:
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        tangents[1:-1] = pts[2:] - pts[:-2]

    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    safe = np.where(norms > 1e-12, norms, 1.0)
    tx = tangents[:, 0] / safe
    ty = tangents[:, 1] / safe
    # Degenerate zero-length steps fall back to +y normal so polygons stay valid.
    nx = np.where(norms > 1e-12, -ty, 0.0)
    ny = np.where(norms > 1e-12, tx, 1.0)
    return np.stack([nx, ny], axis=-1)


def _expand_per_point(
    value: Any, n_points: int, default: float, name: str
) -> np.ndarray:
    """Broadcast a scalar or validate a per-point numeric sequence."""
    if value is None:
        return np.full(n_points, default, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_points, float(arr), dtype=np.float64)
    if arr.shape != (n_points,):
        raise ValueError(f"{name} length {arr.shape} must match {n_points} points")
    return arr


def export_variable_width_svg(
    strokes: Sequence[Mapping[str, Any]],
    width_mm: float,
    height_mm: float,
    out_path: str | Path | None = None,
) -> str:
    """Serialize variable-width center-line stroke/ghost outlines to standalone SVG.

    Each entry in ``strokes`` is a mapping supporting:
    - ``points``: sequence of ``(x_mm, y_mm)`` centerline vertices (strokes with
      fewer than 2 vertices are skipped).
    - ``widths``: optional scalar or per-point stroke widths in mm (default ``0.2``).
    - ``confidences`` (or ``confidence``): optional scalar or per-point values in
      ``[0, 1]`` mapped onto the heatmap color ramp (default ``1.0``).
    - ``kind``: optional label such as ``"ink"`` or ``"ghost"`` (default ``"ink"``).
    - ``round``: optional round/iteration metadata stored in ``data-round``.
    - ``label``: optional human-readable ``<title>`` text.

    Parameters
    ----------
    strokes:
        Sequence of stroke specification mappings.
    width_mm:
        Canvas width in millimetres (positive).
    height_mm:
        Canvas height in millimetres (positive).
    out_path:
        Optional filesystem path where UTF-8 SVG markup is written.

    Returns
    -------
    str
        Standalone XML-valid SVG document string.
    """
    if width_mm <= 0.0 or height_mm <= 0.0 or not (
        math.isfinite(width_mm) and math.isfinite(height_mm)
    ):
        raise ValueError("width_mm and height_mm must be finite and positive")

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width_mm:.3f}mm" height="{height_mm:.3f}mm" '
            f'viewBox="0 0 {width_mm:.3f} {height_mm:.3f}">'
        ),
        (
            f'  <rect x="0" y="0" width="{width_mm:.3f}" height="{height_mm:.3f}" '
            f'fill="#f6f3eb"/>'
        ),
    ]

    for idx, stroke in enumerate(strokes):
        pts = np.asarray(stroke.get("points", ()), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            continue
        n_pts = pts.shape[0]
        widths = np.maximum(
            0.0, _expand_per_point(stroke.get("widths"), n_pts, 0.2, "widths")
        )
        conf_src = stroke.get("confidences", stroke.get("confidence"))
        confs = np.clip(
            _expand_per_point(conf_src, n_pts, 1.0, "confidences"), 0.0, 1.0
        )
        kind = str(stroke.get("kind", "ink"))
        round_meta = stroke.get("round")
        label = stroke.get("label")
        mean_conf = float(confs.mean())

        attrs = [
            f'id="stroke-{idx}"',
            f'data-kind="{escape(kind, quote=True)}"',
            f'data-confidence="{mean_conf:.4f}"',
        ]
        if round_meta is not None:
            attrs.append(f'data-round="{escape(str(round_meta), quote=True)}"')
        lines.append(f"  <g {' '.join(attrs)}>")
        if label is not None:
            lines.append(f"    <title>{escape(str(label), quote=False)}</title>")

        normals = _point_normals(pts)
        half = 0.5 * widths[:, None]
        left = pts + normals * half
        right = pts - normals * half

        for seg in range(n_pts - 1):
            seg_conf = 0.5 * float(confs[seg] + confs[seg + 1])
            color = _confidence_color(seg_conf, kind)
            opacity = 0.28 + 0.72 * seg_conf
            quad = (
                f"{left[seg, 0]:.4f},{left[seg, 1]:.4f} "
                f"{left[seg + 1, 0]:.4f},{left[seg + 1, 1]:.4f} "
                f"{right[seg + 1, 0]:.4f},{right[seg + 1, 1]:.4f} "
                f"{right[seg, 0]:.4f},{right[seg, 1]:.4f}"
            )
            lines.append(
                f'    <polygon points="{quad}" fill="{color}" '
                f'fill-opacity="{opacity:.3f}" stroke="none"/>'
            )

        for end in (0, n_pts - 1):
            rad = 0.5 * float(widths[end])
            if rad > 0.0:
                end_conf = float(confs[end])
                color = _confidence_color(end_conf, kind)
                opacity = 0.28 + 0.72 * end_conf
                lines.append(
                    f'    <circle cx="{pts[end, 0]:.4f}" cy="{pts[end, 1]:.4f}" '
                    f'r="{rad:.4f}" fill="{color}" fill-opacity="{opacity:.3f}"/>'
                )
        lines.append("  </g>")

    lines.append("</svg>")
    svg = "\n".join(lines) + "\n"

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg
