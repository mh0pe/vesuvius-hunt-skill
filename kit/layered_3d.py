"""Scroll-agnostic layered 3D mesh extraction and GLB/STL/HTML exporters.

Depends only on NumPy, SciPy, and the Python standard library (no trimesh, vtk,
or CDN-hosted JavaScript). Supports 2D ``(L, H, W)`` and 3D ``(L, D, H, W)``
multi-reader/multi-depth stacks with optional ``(H, W, 3)`` ``tifxyz``-style
surface coordinates.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

# Colorblind-friendly RGBA palette cycled deterministically across layers.
DEFAULT_PALETTE: tuple[tuple[float, float, float, float], ...] = (
    (0.15, 0.50, 0.80, 1.0),
    (0.84, 0.16, 0.47, 1.0),
    (0.93, 0.67, 0.12, 1.0),
    (0.20, 0.54, 0.24, 1.0),
    (0.36, 0.23, 0.63, 1.0),
    (0.84, 0.28, 0.13, 1.0),
    (0.12, 0.62, 0.62, 1.0),
    (0.35, 0.35, 0.38, 1.0),
)


@dataclass(frozen=True)
class LayerMesh:
    """Partitioned triangle mesh for one reader or evidence layer."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    color: tuple[float, float, float, float]
    flat_vertices: np.ndarray | None = None


def _empty_layer(
    name: str, color: tuple[float, float, float, float]
) -> LayerMesh:
    empty_f = np.zeros((0, 3), dtype=np.float32)
    empty_i = np.zeros((0, 3), dtype=np.uint32)
    return LayerMesh(
        name=name,
        vertices=empty_f,
        faces=empty_i,
        normals=empty_f.copy(),
        color=color,
        flat_vertices=empty_f.copy(),
    )


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals with +Z fallback for degenerates."""
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((len(vertices), 3), dtype=np.float32)
    v = vertices.astype(np.float64)
    tri_n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    acc = np.zeros_like(v)
    for corner in range(3):
        np.add.at(acc, faces[:, corner], tri_n)
    lengths = np.linalg.norm(acc, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    out = np.where(lengths > 1e-12, acc / safe, np.array([[0.0, 0.0, 1.0]]))
    return out.astype(np.float32)


def _clean_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    flat_vertices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop degenerate triangles and compact unused vertices."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.uint32)
    flat = verts if flat_vertices is None else np.asarray(flat_vertices, dtype=np.float32)
    if len(tris) == 0:
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return empty_f, np.zeros((0, 3), dtype=np.uint32), empty_f.copy()

    tri_cross = np.cross(
        verts[tris[:, 1]] - verts[tris[:, 0]],
        verts[tris[:, 2]] - verts[tris[:, 0]],
    )
    finite_tri = (
        np.isfinite(verts[tris]).all(axis=(1, 2))
        & np.isfinite(flat[tris]).all(axis=(1, 2))
        & (np.linalg.norm(tri_cross, axis=1) > 1e-12)
    )
    tris = tris[finite_tri]
    if len(tris) == 0:
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return empty_f, np.zeros((0, 3), dtype=np.uint32), empty_f.copy()

    used, inverse = np.unique(tris, return_inverse=True)
    return verts[used], inverse.reshape(-1, 3).astype(np.uint32), flat[used]


def _corner_grid_from_centers(coords_xyz: np.ndarray) -> np.ndarray:
    """Extrapolate ``(H+1, W+1, 3)`` quad corners from ``(H, W, 3)`` pixel centers."""
    h, w, _ = coords_xyz.shape
    pad = np.empty((h + 2, w + 2, 3), dtype=np.float64)
    pad[1:-1, 1:-1] = coords_xyz

    if h >= 2:
        pad[0, 1:-1] = 2.0 * coords_xyz[0] - coords_xyz[1]
        pad[-1, 1:-1] = 2.0 * coords_xyz[-1] - coords_xyz[-2]
    else:
        pad[0, 1:-1] = coords_xyz[0] + np.array([0.0, -1.0, 0.0])
        pad[-1, 1:-1] = coords_xyz[0] + np.array([0.0, 1.0, 0.0])

    if w >= 2:
        pad[:, 0] = 2.0 * pad[:, 1] - pad[:, 2]
        pad[:, -1] = 2.0 * pad[:, -2] - pad[:, -3]
    else:
        pad[:, 0] = pad[:, 1] + np.array([-1.0, 0.0, 0.0])
        pad[:, -1] = pad[:, 1] + np.array([1.0, 0.0, 0.0])

    # Average each 2x2 neighborhood using nanmean so boundary NaNs do not poison corners.
    quads = np.stack(
        [pad[:-1, :-1], pad[:-1, 1:], pad[1:, :-1], pad[1:, 1:]],
        axis=0,
    )
    valid = np.isfinite(quads).all(axis=-1, keepdims=True)
    count = valid.sum(axis=0)
    total = np.where(valid, quads, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _surface_normals_hw(coords_xyz: np.ndarray) -> np.ndarray:
    """Estimate smooth unit normals at every ``(H, W)`` surface coordinate."""
    h, w, _ = coords_xyz.shape
    dy = np.gradient(coords_xyz, axis=0) if h >= 2 else np.tile([0.0, 1.0, 0.0], (h, w, 1))
    dx = np.gradient(coords_xyz, axis=1) if w >= 2 else np.tile([1.0, 0.0, 0.0], (h, w, 1))
    nrm = np.cross(dx, dy)
    lens = np.linalg.norm(nrm, axis=-1, keepdims=True)
    safe = np.where(np.isfinite(lens) & (lens > 1e-12), lens, 1.0)
    return np.where(
        np.isfinite(lens) & (lens > 1e-12),
        nrm / safe,
        np.array([0.0, 0.0, 1.0]),
    )


def _build_2d_layer(
    field: np.ndarray,
    layer_idx: int,
    name: str,
    color: tuple[float, float, float, float],
    level: float,
    coords_xyz: np.ndarray | None,
    flatten: bool,
) -> LayerMesh:
    h, w = field.shape
    active = np.isfinite(field) & (field >= level)
    if coords_xyz is not None:
        active &= np.isfinite(coords_xyz).all(axis=-1)
    if not active.any():
        return _empty_layer(name, color)

    rr, cc = np.nonzero(active)
    yy = np.arange(h + 1, dtype=np.float64)
    xx = np.arange(w + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xx, yy)
    flat_corners = np.stack([gx, gy, np.full_like(gx, layer_idx * 0.1)], axis=-1)

    if coords_xyz is not None:
        rolled_corners = _corner_grid_from_centers(coords_xyz)
    else:
        relief = np.zeros((h + 1, w + 1), dtype=np.float64)
        hits = np.zeros((h + 1, w + 1), dtype=np.float64)
        vals = np.where(active, field.astype(np.float64), 0.0)
        for dr in (0, 1):
            for dc in (0, 1):
                relief[dr : h + dr, dc : w + dc] += vals
                hits[dr : h + dr, dc : w + dc] += active
        z_vals = layer_idx * 0.25 + relief / np.maximum(hits, 1.0)
        rolled_corners = np.stack([gx, gy, z_vals], axis=-1)

    stride = w + 1
    v00 = rr * stride + cc
    v01 = rr * stride + (cc + 1)
    v10 = (rr + 1) * stride + cc
    v11 = (rr + 1) * stride + (cc + 1)
    t1 = np.stack([v00, v01, v11], axis=-1)
    t2 = np.stack([v00, v11, v10], axis=-1)
    faces = np.concatenate([t1, t2], axis=0).astype(np.uint32)

    flat_verts = flat_corners.reshape(-1, 3)
    rolled_verts = rolled_corners.reshape(-1, 3)
    primary = flat_verts if flatten else rolled_verts
    verts, faces, flat_out = _clean_mesh(primary, faces, flat_verts)
    if len(faces) == 0:
        return _empty_layer(name, color)
    return LayerMesh(
        name=name,
        vertices=verts,
        faces=faces,
        normals=_vertex_normals(verts, faces),
        color=color,
        flat_vertices=flat_out,
    )


# Six outward voxel-face definitions: (offset, 4 corner offsets in CCW order from outside).
_VOXEL_FACES: tuple[tuple[tuple[int, int, int], tuple[tuple[int, int, int], ...]], ...] = (
    ((-1, 0, 0), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1))),
    ((1, 0, 0), ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))),
    ((0, -1, 0), ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0))),
    ((0, 1, 0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))),
    ((0, 0, 1), ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1))),
)


def _map_3d_corners(
    corners_zyx: np.ndarray,
    d_size: int,
    coords_xyz: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rolled_xyz, flat_xyz)`` for voxel corner indices ``(N, 3)``."""
    z_c = corners_zyx[:, 0].astype(np.float64) - 0.5 * d_size
    y_c = corners_zyx[:, 1].astype(np.float64)
    x_c = corners_zyx[:, 2].astype(np.float64)
    flat = np.stack([x_c, y_c, z_c], axis=-1)
    if coords_xyz is None:
        return flat.copy(), flat

    surf_corners = _corner_grid_from_centers(coords_xyz)
    nrm_corners = _corner_grid_from_centers(_surface_normals_hw(coords_xyz))
    iy = corners_zyx[:, 1]
    ix = corners_zyx[:, 2]
    base = surf_corners[iy, ix]
    nrm = nrm_corners[iy, ix]
    lens = np.linalg.norm(nrm, axis=-1, keepdims=True)
    safe = np.where(np.isfinite(lens) & (lens > 1e-12), lens, 1.0)
    unit = np.where(
        np.isfinite(lens) & (lens > 1e-12),
        nrm / safe,
        np.array([0.0, 0.0, 1.0]),
    )
    rolled = base + unit * z_c[:, None]
    return rolled, flat


def _build_3d_layer(
    vol: np.ndarray,
    name: str,
    color: tuple[float, float, float, float],
    level: float,
    coords_xyz: np.ndarray | None,
    flatten: bool,
) -> LayerMesh:
    d_size, h_size, w_size = vol.shape
    occ = np.isfinite(vol) & (vol >= level)
    if coords_xyz is not None:
        occ &= np.isfinite(coords_xyz).all(axis=-1)[None, :, :]
    if not occ.any():
        return _empty_layer(name, color)

    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    quad_corners: list[np.ndarray] = []
    for (dz, dy, dx), corners in _VOXEL_FACES:
        neighbor = padded[
            1 + dz : 1 + dz + d_size,
            1 + dy : 1 + dy + h_size,
            1 + dx : 1 + dx + w_size,
        ]
        exposed = occ & ~neighbor
        if not exposed.any():
            continue
        zz, yy, xx = np.nonzero(exposed)
        base = np.stack([zz, yy, xx], axis=-1)[:, None, :]
        offsets = np.asarray(corners, dtype=np.int64)[None, :, :]
        quad_corners.append(base + offsets)

    all_quads = np.concatenate(quad_corners, axis=0).reshape(-1, 3)
    unique_corners, inverse = np.unique(all_quads, axis=0, return_inverse=True)
    quad_idx = inverse.reshape(-1, 4).astype(np.uint32)
    t1 = quad_idx[:, [0, 1, 2]]
    t2 = quad_idx[:, [0, 2, 3]]
    faces = np.concatenate([t1, t2], axis=0)

    rolled, flat = _map_3d_corners(unique_corners, d_size, coords_xyz)
    primary = flat if flatten else rolled
    verts, faces, flat_out = _clean_mesh(primary, faces, flat)
    if len(faces) == 0:
        return _empty_layer(name, color)
    return LayerMesh(
        name=name,
        vertices=verts,
        faces=faces,
        normals=_vertex_normals(verts, faces),
        color=color,
        flat_vertices=flat_out,
    )


def build_layered_mesh(
    volume_stack: np.ndarray,
    coords_zyx: np.ndarray | None = None,
    layer_names: Sequence[str] | None = None,
    level: float = 0.5,
    flatten: bool = False,
) -> list[LayerMesh]:
    """Convert a 2D or 3D multi-layer evidence stack into partitioned triangle meshes.

    Parameters
    ----------
    volume_stack:
        Array of shape ``(L, H, W)`` for 2D layer maps or ``(L, D, H, W)`` for
        3D voxel layers. Empty layers produce a zero-triangle :class:`LayerMesh`
        preserving layer order and metadata.
    coords_zyx:
        Optional ``(H, W, 3)`` surface coordinates ordered ``(z, y, x)`` (as
        returned by ``kit.mesh.load_tifxyz``). Converted to right-handed
        ``(x, y, z)`` world space.
    layer_names:
        Optional display names of length ``L``.
    level:
        Threshold separating active surface/voxel regions from background.
    flatten:
        When ``True``, store flattened grid coordinates in ``vertices`` instead
        of rolled surface coordinates. Both views are retained when possible so
        the HTML viewer can toggle between rolled and flat projections.

    Returns
    -------
    list[LayerMesh]
        One :class:`LayerMesh` per input layer.
    """
    stack = np.asarray(volume_stack, dtype=np.float32)
    if stack.ndim not in (3, 4):
        raise ValueError(
            f"volume_stack must have shape (L, H, W) or (L, D, H, W), got {stack.shape}"
        )
    n_layers = stack.shape[0]
    h_size, w_size = stack.shape[-2], stack.shape[-1]

    if layer_names is None:
        names = [f"layer_{i}" for i in range(n_layers)]
    else:
        names = [str(n) for n in layer_names]
        if len(names) != n_layers:
            raise ValueError(
                f"layer_names length {len(names)} does not match {n_layers} layers"
            )

    coords_xyz: np.ndarray | None = None
    if coords_zyx is not None:
        zyx = np.asarray(coords_zyx, dtype=np.float64)
        if zyx.shape != (h_size, w_size, 3):
            raise ValueError(
                f"coords_zyx shape {zyx.shape} must match ({h_size}, {w_size}, 3)"
            )
        coords_xyz = zyx[..., [2, 1, 0]]

    meshes: list[LayerMesh] = []
    for idx in range(n_layers):
        color = DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)]
        if stack.ndim == 3:
            mesh = _build_2d_layer(
                stack[idx], idx, names[idx], color, float(level), coords_xyz, flatten
            )
        else:
            mesh = _build_3d_layer(
                stack[idx], names[idx], color, float(level), coords_xyz, flatten
            )
        meshes.append(mesh)
    return meshes


def export_glb(layers: Sequence[LayerMesh], out_path: str | Path) -> Path:
    """Write a spec-compliant binary glTF 2.0 (``.glb``) with named layer nodes.

    Each non-empty layer includes ``POSITION`` (``FLOAT VEC3`` with ``min``/
    ``max``), ``NORMAL`` (``FLOAT VEC3``), ``COLOR_0`` (normalized
    ``UNSIGNED_BYTE VEC4``), ``SCALAR`` ``UNSIGNED_INT`` triangle indices, and a
    double-sided PBR material matching ``layer.color``. Empty layers remain as
    named nodes without a mesh attachment. Chunks are padded to 4-byte
    boundaries per the glTF 2.0 specification.
    """
    bin_buf = bytearray()
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "vesuvius-hunt-skill layered_3d"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
    }

    def add_view(arr: np.ndarray, target: int) -> int:
        bin_buf.extend(b"\x00" * (-len(bin_buf) % 4))
        raw = np.ascontiguousarray(arr).tobytes()
        offset = len(bin_buf)
        bin_buf.extend(raw)
        gltf["bufferViews"].append(
            {"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target}
        )
        return len(gltf["bufferViews"]) - 1

    def add_accessor(
        view: int,
        acc_type: str,
        comp_type: int,
        count: int,
        **extras: Any,
    ) -> int:
        entry: dict[str, Any] = {
            "bufferView": view,
            "type": acc_type,
            "componentType": comp_type,
            "count": int(count),
        }
        entry.update(extras)
        gltf["accessors"].append(entry)
        return len(gltf["accessors"]) - 1

    for layer in layers:
        r, g, b, a = (min(max(float(c), 0.0), 1.0) for c in layer.color)
        node: dict[str, Any] = {"name": layer.name}
        if len(layer.faces) > 0 and len(layer.vertices) > 0:
            verts = np.asarray(layer.vertices, dtype="<f4")
            norms = np.asarray(layer.normals, dtype="<f4")
            faces = np.asarray(layer.faces, dtype="<u4")
            rgba = np.rint(np.array([r, g, b, a]) * 255.0).astype(np.uint8)
            colors = np.broadcast_to(rgba, (len(verts), 4)).copy()

            pos_acc = add_accessor(
                add_view(verts, 34962),
                "VEC3",
                5126,
                len(verts),
                min=verts.min(axis=0).tolist(),
                max=verts.max(axis=0).tolist(),
            )
            nrm_acc = add_accessor(add_view(norms, 34962), "VEC3", 5126, len(norms))
            col_acc = add_accessor(
                add_view(colors, 34962), "VEC4", 5121, len(colors), normalized=True
            )
            idx_acc = add_accessor(
                add_view(faces.reshape(-1), 34963), "SCALAR", 5125, faces.size
            )

            material: dict[str, Any] = {
                "name": layer.name,
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [r, g, b, a],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
            }
            if a < 1.0:
                material["alphaMode"] = "BLEND"
            mat_idx = len(gltf["materials"])
            gltf["materials"].append(material)

            mesh_idx = len(gltf["meshes"])
            gltf["meshes"].append(
                {
                    "name": layer.name,
                    "primitives": [
                        {
                            "attributes": {
                                "POSITION": pos_acc,
                                "NORMAL": nrm_acc,
                                "COLOR_0": col_acc,
                            },
                            "indices": idx_acc,
                            "material": mat_idx,
                        }
                    ],
                }
            )
            node["mesh"] = mesh_idx
        else:
            node["extras"] = {"empty": True}

        node_idx = len(gltf["nodes"])
        gltf["nodes"].append(node)
        gltf["scenes"][0]["nodes"].append(node_idx)

    chunks = bytearray()
    if bin_buf:
        bin_buf.extend(b"\x00" * (-len(bin_buf) % 4))
        gltf["buffers"].append({"byteLength": len(bin_buf)})
    else:
        del gltf["buffers"]
        del gltf["bufferViews"]
        del gltf["accessors"]

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    chunks.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    chunks.extend(json_bytes)
    if bin_buf:
        chunks.extend(struct.pack("<II", len(bin_buf), 0x004E4942))
        chunks.extend(bin_buf)

    total_len = 12 + len(chunks)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    dest.write_bytes(header + bytes(chunks))
    return dest


_STL_DTYPE = np.dtype(
    [
        ("normal", "<f4", 3),
        ("v0", "<f4", 3),
        ("v1", "<f4", 3),
        ("v2", "<f4", 3),
        ("attr", "<u2"),
    ]
)


def export_stl(layers: Sequence[LayerMesh], out_path: str | Path) -> Path:
    """Write a binary STL file with exact triangle count and outward face normals.

    The output byte size is always ``84 + 50 * n_triangles``.
    """
    tri_blocks: list[np.ndarray] = []
    for layer in layers:
        if len(layer.faces) == 0 or len(layer.vertices) == 0:
            continue
        verts = np.asarray(layer.vertices, dtype="<f4")
        faces = np.asarray(layer.faces, dtype=np.int64)
        tri_blocks.append(verts[faces])

    if tri_blocks:
        tris = np.concatenate(tri_blocks, axis=0)
        n_tri = len(tris)
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
        raw_n = np.cross(v1.astype(np.float64) - v0, v2.astype(np.float64) - v0)
        lens = np.linalg.norm(raw_n, axis=1, keepdims=True)
        safe = np.where(lens > 1e-12, lens, 1.0)
        normals = np.where(lens > 1e-12, raw_n / safe, 0.0).astype("<f4")
        records = np.zeros(n_tri, dtype=_STL_DTYPE)
        records["normal"] = normals
        records["v0"] = v0
        records["v1"] = v1
        records["v2"] = v2
        body = records.tobytes()
    else:
        n_tri = 0
        body = b""

    header = b"vesuvius-hunt-skill binary STL".ljust(80, b"\x00")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(header + struct.pack("<I", n_tri) + body)
    return dest


def _safe_json_for_html(payload: Any) -> str:
    """Serialize JSON safely for inline ``<script type='application/json'>``."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def export_layered_html(
    layers: Sequence[LayerMesh],
    title: str,
    out_path: str | Path,
) -> Path:
    """Write a self-contained offline HTML5 Canvas 3D layered mesh viewer.

    Includes toggleable per-layer checkboxes, drag-to-orbit, wheel zoom, a
    rolled/flat projection switch, and zero external or CDN dependencies.
    """
    safe_title = escape(str(title), quote=True)
    payload: list[dict[str, Any]] = []
    for layer in layers:
        r, g, b, a = (min(max(float(c), 0.0), 1.0) for c in layer.color)
        rolled = np.asarray(layer.vertices, dtype=np.float32)
        flat = (
            rolled
            if layer.flat_vertices is None
            else np.asarray(layer.flat_vertices, dtype=np.float32)
        )
        faces = np.asarray(layer.faces, dtype=np.int64)
        payload.append(
            {
                "name": str(layer.name),
                "color": [round(r, 4), round(g, 4), round(b, 4), round(a, 4)],
                "rolled": np.round(rolled, 4).tolist(),
                "flat": np.round(flat, 4).tolist(),
                "faces": faces.tolist(),
            }
        )

    data_json = _safe_json_for_html(payload)
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
*{{box-sizing:border-box}}
html,body{{margin:0;height:100%;overflow:hidden;background:#f2efe8;color:#1d1c20;font:14px/1.4 system-ui,sans-serif}}
canvas{{position:fixed;inset:0;width:100%;height:100%;display:block;cursor:grab;touch-action:none}}
canvas:active{{cursor:grabbing}}
#panel{{position:fixed;top:12px;left:12px;width:272px;max-height:calc(100% - 24px);overflow:auto;background:#fffdf8;border:1px solid #d7d1c5;border-radius:10px;padding:12px 14px}}
h1{{font-size:16px;margin:0 0 8px;line-height:1.25}}
.row{{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px}}
button{{font:inherit;padding:5px 8px;border:1px solid #b8b1a3;border-radius:6px;background:#fff;color:#1d1c20;cursor:pointer}}
button[aria-pressed="true"]{{background:#1d1c20;border-color:#1d1c20;color:#fff}}
#layers label{{display:flex;align-items:center;gap:8px;padding:2px 0;cursor:pointer}}
.swatch{{width:12px;height:12px;border-radius:3px;flex:none}}
#status{{margin-top:8px;font-size:12px;color:#5c5952}}
</style>
</head>
<body>
<canvas id="view" aria-label="Interactive layered 3D viewer. Drag to orbit, wheel to zoom."></canvas>
<section id="panel">
  <h1>{safe_title}</h1>
  <div class="row">
    <button id="btn-rolled" aria-pressed="true" type="button">Rolled</button>
    <button id="btn-flat" aria-pressed="false" type="button">Flat</button>
  </div>
  <div id="layers"></div>
  <div id="status"></div>
</section>
<script type="application/json" id="layer-data">{data_json}</script>
<script>
(function(){{
  const data = JSON.parse(document.getElementById("layer-data").textContent);
  const canvas = document.getElementById("view");
  const ctx = canvas.getContext("2d");
  const layerBox = document.getElementById("layers");
  const statusEl = document.getElementById("status");
  const btnRolled = document.getElementById("btn-rolled");
  const btnFlat = document.getElementById("btn-flat");

  const visible = data.map(() => true);
  let mode = "rolled";
  let yaw = 0.45, pitch = 0.35, zoom = 1.0;
  let dragging = false, lastX = 0, lastY = 0;

  data.forEach((layer, idx) => {{
    const label = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = true;
    cb.addEventListener("change", () => {{ visible[idx] = cb.checked; draw(); }});
    const sw = document.createElement("span");
    sw.className = "swatch";
    const c = layer.color;
    sw.style.background = `rgba(${{Math.round(c[0]*255)}},${{Math.round(c[1]*255)}},${{Math.round(c[2]*255)}},${{c[3]}})`;
    const txt = document.createElement("span");
    txt.textContent = `${{layer.name}} (${{layer.faces.length}})`;
    label.appendChild(cb);
    label.appendChild(sw);
    label.appendChild(txt);
    layerBox.appendChild(label);
  }});

  function boundsFor(currentMode) {{
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const layer of data) {{
      const pts = layer[currentMode];
      for (const p of pts) {{
        if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
        if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
      }}
    }}
    if (!isFinite(minX)) return {{cx:0, cy:0, cz:0, span:1}};
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4);
    return {{cx:(minX+maxX)/2, cy:(minY+maxY)/2, cz:(minZ+maxZ)/2, span}};
  }}

  function resize() {{
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }}

  function project(p, b, cy, sy, cp, sp, scale, ox, oy) {{
    const x = p[0] - b.cx, y = p[1] - b.cy, z = p[2] - b.cz;
    const x1 = cy * x + sy * z;
    const z1 = -sy * x + cy * z;
    const y2 = cp * y - sp * z1;
    const z2 = sp * y + cp * z1;
    return [ox + x1 * scale, oy - y2 * scale, z2];
  }}

  function draw() {{
    const w = window.innerWidth, h = window.innerHeight;
    ctx.clearRect(0, 0, w, h);
    const b = boundsFor(mode);
    const scale = Math.min(w, h) * 0.65 * zoom / b.span;
    const ox = w * 0.56, oy = h * 0.5;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);

    const tris = [];
    let triCount = 0;
    data.forEach((layer, li) => {{
      if (!visible[li]) return;
      const pts = layer[mode];
      const proj = pts.map(p => project(p, b, cy, sy, cp, sp, scale, ox, oy));
      const c = layer.color;
      for (const f of layer.faces) {{
        const a = proj[f[0]], d = proj[f[1]], e = proj[f[2]];
        if (!a || !d || !e) continue;
        const ux = d[0] - a[0], uy = d[1] - a[1], uz = d[2] - a[2];
        const vx = e[0] - a[0], vy = e[1] - a[1], vz = e[2] - a[2];
        const nz = ux * vy - uy * vx;
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const len = Math.hypot(nx, ny, nz) || 1;
        const shade = 0.42 + 0.58 * Math.abs(nz / len);
        tris.push({{
          z: (a[2] + d[2] + e[2]) / 3,
          a, d, e,
          fill: `rgba(${{Math.round(c[0]*255*shade)}},${{Math.round(c[1]*255*shade)}},${{Math.round(c[2]*255*shade)}},${{c[3]}})`
        }});
        triCount += 1;
      }}
    }});

    tris.sort((p, q) => p.z - q.z);
    for (const t of tris) {{
      ctx.beginPath();
      ctx.moveTo(t.a[0], t.a[1]);
      ctx.lineTo(t.d[0], t.d[1]);
      ctx.lineTo(t.e[0], t.e[1]);
      ctx.closePath();
      ctx.fillStyle = t.fill;
      ctx.fill();
    }}
    statusEl.textContent = `${{triCount}} triangles shown (${{mode}})`;
  }}

  function setMode(next) {{
    mode = next;
    btnRolled.setAttribute("aria-pressed", String(next === "rolled"));
    btnFlat.setAttribute("aria-pressed", String(next === "flat"));
    draw();
  }}

  btnRolled.addEventListener("click", () => setMode("rolled"));
  btnFlat.addEventListener("click", () => setMode("flat"));
  canvas.addEventListener("pointerdown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); }});
  canvas.addEventListener("pointermove", e => {{
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
    draw();
  }});
  canvas.addEventListener("pointerup", () => {{ dragging = false; }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    zoom = Math.max(0.2, Math.min(12.0, zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
    draw();
  }}, {{passive:false}});
  window.addEventListener("resize", resize);
  resize();
}})();
</script>
</body>
</html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html_doc, encoding="utf-8")
    return dest
