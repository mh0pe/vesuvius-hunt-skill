"""Offline synthetic unit tests for kit/evidence_fusion.py and kit/layered_3d.py."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from kit.evidence_fusion import (
    auto_level_layer,
    contrast_and_ghost_metrics,
    export_variable_width_svg,
    relative_stroke_mask,
    strongest_plate,
    sum_log_odds,
)
from kit.layered_3d import (
    LayerMesh,
    _clean_mesh,
    _vertex_normals,
    build_layered_mesh,
    export_glb,
    export_layered_html,
    export_stl,
)


# ---------------------------------------------------------------------------
# kit/evidence_fusion.py
# ---------------------------------------------------------------------------


def test_auto_level_layer_baseline_and_faint_preservation():
    arr = np.array(
        [
            [0.0, np.nan, 0.10, 0.20],
            [0.20, 0.20, 0.30, 0.50],
            [0.15, 0.20, 0.80, 1.00],
        ],
        dtype=np.float32,
    )
    out = auto_level_layer(arr, clip_quantile=0.9)
    assert out.dtype == np.float32
    assert np.isnan(out[0, 0]) and np.isnan(out[0, 1])
    # Median of valid values [0.1,0.15,0.2,0.2,0.2,0.2,0.3,0.5,0.8,1.0] is 0.2.
    assert np.isclose(out[0, 3], 0.0, atol=1e-6)
    # Values below median remain negative rather than clipped to zero.
    assert out[0, 2] < 0.0
    assert out[2, 0] < 0.0
    assert out[0, 2] < out[2, 0]
    # Top outlier above clip_quantile caps at 1.0.
    assert np.isclose(out[2, 3], 1.0, atol=1e-6)
    assert 0.0 < out[1, 2] < out[1, 3] < 1.0


def test_auto_level_layer_mask_and_edge_cases():
    arr = np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32)
    mask = np.array([[True, True], [False, True]])
    out = auto_level_layer(arr, mask=mask, clip_quantile=1.0)
    assert np.isnan(out[1, 0])
    assert np.isclose(out[0, 1], 0.0)
    assert np.isclose(out[0, 0], -0.5)
    assert np.isclose(out[1, 1], 1.0)

    # All-NaN, all-zero, and empty-mask inputs stay NaN cleanly.
    for empty in (
        np.full((2, 3), np.nan, dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
    ):
        res = auto_level_layer(empty)
        assert res.shape == (2, 3) and np.all(np.isnan(res))

    res_masked = auto_level_layer(arr, mask=np.zeros_like(mask))
    assert np.all(np.isnan(res_masked))

    # Constant layer maps valid entries to 0.0 without division by zero.
    const = np.array([[0.0, 0.3], [0.3, np.nan]], dtype=np.float32)
    res_const = auto_level_layer(const)
    assert np.isnan(res_const[0, 0]) and np.isnan(res_const[1, 1])
    assert np.isclose(res_const[0, 1], 0.0) and np.isclose(res_const[1, 0], 0.0)

    with pytest.raises(ValueError, match="clip_quantile"):
        auto_level_layer(arr, clip_quantile=0.0)
    with pytest.raises(ValueError, match="clip_quantile"):
        auto_level_layer(arr, clip_quantile=1.1)
    with pytest.raises(ValueError, match="mask shape"):
        auto_level_layer(arr, mask=np.ones((3, 3), dtype=bool))


def test_sum_log_odds_additive_and_missing_handling():
    l0 = np.array([[0.2, 0.5, 0.2], [np.nan, np.nan, 0.2]], dtype=np.float32)
    l1 = np.array([[0.2, 0.5, 0.2], [0.7, np.nan, 0.2]], dtype=np.float32)
    l_nan = np.full_like(l0, np.nan)

    fused = sum_log_odds([l0, l1, l_nan], medians=[0.2, 0.2, 0.5], eps=0.02)
    assert fused.dtype == np.float32
    # Papyrus at median contributes 0.0 across all layers.
    assert np.isclose(fused[0, 0], 0.0, atol=1e-6)
    # Two layers agreeing at 0.5 sum strictly above one layer alone.
    single = sum_log_odds([l0], medians=[0.2], eps=0.02)
    assert np.isclose(fused[0, 1], 2.0 * single[0, 1], atol=1e-5)
    assert fused[0, 1] > single[0, 1] > 0.0
    # Missing in layer 0 still preserves layer 1 observation.
    expected = math.log(0.7 / 0.3) - math.log(0.2 / 0.8)
    assert np.isclose(fused[1, 0], expected, atol=1e-5)
    # Missing in all layers stays NaN.
    assert np.isnan(fused[1, 1])

    # Automatic median estimation when medians=None.
    auto = sum_log_odds([l0, l1])
    assert np.isclose(auto[0, 0], 0.0, atol=1e-6)
    assert auto[0, 1] > 0.0

    with pytest.raises(ValueError, match="eps"):
        sum_log_odds([l0], eps=0.5)
    with pytest.raises(ValueError, match="empty"):
        sum_log_odds([])
    with pytest.raises(ValueError, match="shape"):
        sum_log_odds([l0, np.zeros((3, 3))])
    with pytest.raises(ValueError, match="medians length"):
        sum_log_odds([l0, l1], medians=[0.2])
    with pytest.raises(ValueError, match="finite"):
        sum_log_odds([l0, l1], medians=[0.2, float("nan")])


def test_strongest_plate_and_argmax():
    a = np.array([[0.1, 0.8, np.nan], [0.5, np.nan, 0.4]], dtype=np.float32)
    b = np.array([[0.6, 0.8, np.nan], [0.2, 0.3, 0.9]], dtype=np.float32)
    c = np.array([[0.3, 0.2, np.nan], [np.nan, 0.1, 0.5]], dtype=np.float32)

    mx, idx = strongest_plate([a, b, c])
    assert mx.dtype == np.float32 and idx.dtype == np.int32
    assert np.isclose(mx[0, 0], 0.6) and idx[0, 0] == 1
    # Tie breaks deterministically toward lowest reader index.
    assert np.isclose(mx[0, 1], 0.8) and idx[0, 1] == 0
    # All-NaN location emits NaN and -1 sentinel.
    assert np.isnan(mx[0, 2]) and idx[0, 2] == -1
    assert np.isclose(mx[1, 0], 0.5) and idx[1, 0] == 0
    assert np.isclose(mx[1, 1], 0.3) and idx[1, 1] == 1
    assert np.isclose(mx[1, 2], 0.9) and idx[1, 2] == 1

    with pytest.raises(ValueError, match="empty"):
        strongest_plate([])
    with pytest.raises(ValueError, match="shape"):
        strongest_plate([a, np.zeros((1, 1))])


def test_relative_stroke_mask_preserves_ghost_and_trims_halo():
    scores = np.zeros((9, 15), dtype=np.float32)
    # Strong stroke component: peak 1.0 with 0.35 halo skirt (trimmed at 0.5).
    scores[2:5, 2:5] = 0.35
    scores[3, 3] = 1.0
    # Isolated faint ghost component: peak 0.16 with 0.06 skirt (kept >= 0.08).
    scores[2:5, 10:13] = 0.06
    scores[3, 11] = 0.16
    # Sub-floor noise speck and NaN hole.
    scores[7, 7] = 0.04
    scores[0, 0] = np.nan

    mask = relative_stroke_mask(scores, baseline=0.0, frac=0.5, min_height=0.05)
    assert mask.dtype == bool
    assert bool(mask[3, 3]) is True
    assert bool(mask[2, 2]) is False
    # Faint ghost peak survives even though it is well below 0.5 of the strong stroke.
    assert bool(mask[3, 11]) is True
    assert bool(mask[2, 10]) is False
    assert bool(mask[7, 7]) is False
    assert bool(mask[0, 0]) is False

    # Non-zero baseline and 3D stack.
    vol = np.full((3, 3, 3), 0.2, dtype=np.float32)
    vol[1, 1, 1] = 0.4
    mask3 = relative_stroke_mask(vol, baseline=0.2, frac=0.5, min_height=0.05)
    assert int(mask3.sum()) == 1 and bool(mask3[1, 1, 1]) is True

    # Empty / all-NaN / all-below-floor returns all False.
    assert not relative_stroke_mask(np.full((3, 3), np.nan)).any()

    with pytest.raises(ValueError, match="frac"):
        relative_stroke_mask(scores, frac=0.0)
    with pytest.raises(ValueError, match="min_height"):
        relative_stroke_mask(scores, min_height=-0.1)


def test_contrast_and_ghost_metrics():
    plate = np.array(
        [
            [0.9, 0.8, 0.6, 0.2],
            [0.1, 0.1, 0.9, np.nan],
        ],
        dtype=np.float32,
    )
    blank = np.array(
        [
            [0.8, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.9],
        ],
        dtype=np.float32,
    )
    written_mask = np.ones((2, 4), dtype=bool)
    written_mask[1, 2] = False  # Excluded from matched support.
    clear_mask = np.array([[True, True, False, False], [False, False, False, False]])
    ghost_mask = np.array([[False, False, True, True], [False, False, False, False]])

    m = contrast_and_ghost_metrics(plate, written_mask, clear_mask, ghost_mask, blank)
    assert m["matched_pixels"] == 6.0
    assert m["clear_pixels"] == 2.0
    assert m["ghost_pixels"] == 2.0
    assert np.isclose(m["clear_retention"], 1.0)
    assert np.isclose(m["ghost_retention"], 0.5)
    assert np.isclose(m["written_lit_fraction"], 0.5)
    assert np.isclose(m["blank_lit_fraction"], 1.0 / 6.0)
    assert np.isclose(m["written_vs_blank_ratio"], 3.0)

    # Zero blank lit fraction with positive written -> inf.
    m_inf = contrast_and_ghost_metrics(
        plate, written_mask, clear_mask, ghost_mask, np.zeros_like(blank)
    )
    assert math.isinf(m_inf["written_vs_blank_ratio"])

    # Both zero -> NaN ratio.
    m_zero = contrast_and_ghost_metrics(
        np.zeros_like(plate), written_mask, clear_mask, ghost_mask, np.zeros_like(blank)
    )
    assert math.isnan(m_zero["written_vs_blank_ratio"])

    # Empty matched support -> all NaN rates.
    m_empty = contrast_and_ghost_metrics(
        plate, np.zeros_like(written_mask), clear_mask, ghost_mask, blank
    )
    assert m_empty["matched_pixels"] == 0.0
    assert math.isnan(m_empty["clear_retention"])
    assert math.isnan(m_empty["ghost_retention"])
    assert math.isnan(m_empty["blank_lit_fraction"])
    assert math.isnan(m_empty["written_vs_blank_ratio"])

    with pytest.raises(ValueError, match="clear_mask shape"):
        contrast_and_ghost_metrics(plate, written_mask, np.zeros((1, 1)), ghost_mask, blank)


def test_export_variable_width_svg_valid_xml_and_escaping(tmp_path: Path):
    strokes = [
        {"points": [(1.0, 1.0)]},  # Skipped (< 2 points).
        {
            "points": [(1.0, 2.0), (4.0, 2.5), (7.0, 1.5)],
            "widths": [0.4, 0.8, 0.0],
            "confidences": [0.2, 0.9, 0.6],
            "kind": 'ink" & <primary>',
            "round": "r<1>&\"2\"",
            "label": "stroke <alpha> & beta",
        },
        {
            "points": [(2.0, 5.0), (2.0, 5.0)],  # Zero-length step fallback normal.
            "confidence": 0.4,
            "kind": "ghost",
        },
        {
            "points": [(1.0, 4.0), (5.0, 4.0)],  # Default width & confidence.
        },
    ]
    out_file = tmp_path / "nested" / "heatmap.svg"
    svg = export_variable_width_svg(strokes, width_mm=10.0, height_mm=8.0, out_path=out_file)
    assert out_file.is_file()
    assert out_file.read_text(encoding="utf-8") == svg

    root = ET.fromstring(svg)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    groups = root.findall("svg:g", ns)
    assert len(groups) == 3
    assert groups[0].attrib["data-kind"] == 'ink" & <primary>'
    assert groups[0].attrib["data-round"] == 'r<1>&"2"'
    title = groups[0].find("svg:title", ns)
    assert title is not None and title.text == "stroke <alpha> & beta"
    # First stroke has 2 segments + 1 nonzero endpoint circle (end width 0.0 skipped).
    assert len(groups[0].findall("svg:polygon", ns)) == 2
    assert len(groups[0].findall("svg:circle", ns)) == 1
    assert groups[1].attrib["data-kind"] == "ghost"
    assert "data-round" not in groups[1].attrib

    with pytest.raises(ValueError, match="positive"):
        export_variable_width_svg([], width_mm=0.0, height_mm=5.0)
    with pytest.raises(ValueError, match="widths length"):
        export_variable_width_svg(
            [{"points": [(0, 0), (1, 1)], "widths": [0.2, 0.3, 0.4]}],
            width_mm=5.0,
            height_mm=5.0,
        )


# ---------------------------------------------------------------------------
# kit/layered_3d.py
# ---------------------------------------------------------------------------


def _read_glb(path: Path) -> tuple[int, int, int, dict, bytes]:
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    assert length == len(raw)
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    assert jtype == 0x4E4F534A and jlen % 4 == 0
    jbytes = raw[20 : 20 + jlen]
    doc = json.loads(jbytes.decode("utf-8"))
    pos = 20 + jlen
    if pos < len(raw):
        blen, btype = struct.unpack_from("<II", raw, pos)
        assert btype == 0x004E4942 and blen % 4 == 0
        bbytes = raw[pos + 8 : pos + 8 + blen]
        assert pos + 8 + blen == len(raw)
    else:
        bbytes = b""
    return magic, version, length, doc, bbytes


def test_build_layered_mesh_2d_and_coords():
    stack = np.zeros((3, 3, 4), dtype=np.float32)
    stack[0, 1, 1:3] = 0.9
    stack[1] = 0.0  # Empty layer.
    stack[2, 0:2, 2] = 0.8

    layers = build_layered_mesh(stack, layer_names=["reader_a", "empty_b", "reader_c"])
    assert [m.name for m in layers] == ["reader_a", "empty_b", "reader_c"]
    assert len(layers[0].faces) == 4  # 2 pixels * 2 tris.
    assert len(layers[1].faces) == 0 and len(layers[1].vertices) == 0
    assert len(layers[2].faces) == 4

    # Check flatten=True with synthetic tifxyz-style (H, W, 3) zyx coordinates.
    yy, xx = np.mgrid[0:3, 0:4].astype(np.float64)
    zz = 10.0 + 0.2 * xx
    coords = np.stack([zz, yy, xx], axis=-1)
    coords[0, 2] = np.nan  # Hole invalidates that pixel in reader_c.

    flat_layers = build_layered_mesh(stack, coords_zyx=coords, flatten=True)
    assert len(flat_layers[2].faces) == 2
    assert np.allclose(flat_layers[0].vertices[:, 2], 0.0)
    rolled_layers = build_layered_mesh(stack, coords_zyx=coords, flatten=False)
    assert not np.allclose(rolled_layers[0].vertices[:, 2], 0.0)
    assert rolled_layers[0].flat_vertices is not None

    # 1x1 single-pixel grid with coords_zyx hits H<2 / W<2 fallback branches.
    one = np.array([[[1.0]]], dtype=np.float32)
    one_coords = np.array([[[5.0, 2.0, 3.0]]], dtype=np.float64)
    one_mesh = build_layered_mesh(one, coords_zyx=one_coords)
    assert len(one_mesh[0].faces) == 2

    # Degenerate coords collapse active triangles cleanly to empty layer.
    deg_coords = np.full((3, 4, 3), 5.0, dtype=np.float64)
    deg_mesh = build_layered_mesh(stack[:1], coords_zyx=deg_coords)
    assert len(deg_mesh[0].faces) == 0

    # Direct helper edge cases.
    assert _vertex_normals(np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)).shape == (0, 3)
    verts_deg = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    faces_deg = np.array([[0, 1, 2]], dtype=np.uint32)
    v_empty, f_empty, _ = _clean_mesh(verts_deg, faces_deg)
    assert len(v_empty) == 0 and len(f_empty) == 0
    v_none, f_none, _ = _clean_mesh(verts_deg, np.zeros((0, 3), dtype=np.uint32))
    assert len(v_none) == 0 and len(f_none) == 0

    with pytest.raises(ValueError, match="shape"):
        build_layered_mesh(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="layer_names"):
        build_layered_mesh(stack, layer_names=["only_one"])
    with pytest.raises(ValueError, match="coords_zyx"):
        build_layered_mesh(stack, coords_zyx=np.zeros((2, 2, 3)))


def test_build_layered_mesh_3d_unit_cube_outward_normals_and_coords():
    vol = np.zeros((2, 3, 3, 3), dtype=np.float32)
    vol[0, 1, 1, 1] = 1.0  # Single unit voxel -> 6 faces = 12 triangles.
    # Layer 1 stays empty.

    meshes = build_layered_mesh(vol)
    cube = meshes[0]
    assert len(cube.vertices) == 8
    assert len(cube.faces) == 12
    assert len(meshes[1].faces) == 0

    # Every triangle normal must point strictly away from the voxel center.
    center = cube.vertices.mean(axis=0)
    tris = cube.vertices[cube.faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    tri_centers = tris.mean(axis=1)
    assert np.all(np.sum(normals * (tri_centers - center), axis=1) > 0.0)
    # Signed volume of a unit cube is +1.0.
    signed_vol = float(np.sum(tris[:, 0] * normals) / 6.0)
    assert np.isclose(signed_vol, 1.0, atol=1e-5)

    # 3D stack mapped onto curved surface coordinates + flattened view.
    yy, xx = np.mgrid[0:3, 0:3].astype(np.float64)
    zz = 2.0 + 0.1 * (xx - 1.0) ** 2
    coords = np.stack([zz, yy, xx], axis=-1)
    curved = build_layered_mesh(vol, coords_zyx=coords, flatten=False)
    assert len(curved[0].faces) == 12
    flat = build_layered_mesh(vol, coords_zyx=coords, flatten=True)
    assert np.allclose(flat[0].vertices, cube.vertices)

    # Degenerate 3D coords collapse cleanly to empty layer.
    deg = np.full((3, 3, 3), 1.0, dtype=np.float64)
    assert len(build_layered_mesh(vol[:1], coords_zyx=deg)[0].faces) == 0


def test_export_glb_stl_and_all_empty(tmp_path: Path):
    vol = np.zeros((2, 3, 3, 3), dtype=np.float32)
    vol[0, 1, 1, 1] = 1.0
    layers = build_layered_mesh(vol, layer_names=["alpha", "empty"])
    # Swap color on alpha to exercise translucent BLEND material mode.
    layers[0] = LayerMesh(
        name=layers[0].name,
        vertices=layers[0].vertices,
        faces=layers[0].faces,
        normals=layers[0].normals,
        color=(0.2, 0.4, 0.8, 0.6),
        flat_vertices=layers[0].flat_vertices,
    )

    glb_path = export_glb(layers, tmp_path / "out" / "layers.glb")
    magic, version, _length, doc, bbytes = _read_glb(glb_path)
    assert magic == 0x46546C67
    assert version == 2
    assert len(doc["nodes"]) == 2
    assert doc["nodes"][0]["name"] == "alpha" and doc["nodes"][0]["mesh"] == 0
    assert doc["nodes"][1]["name"] == "empty" and doc["nodes"][1]["extras"] == {"empty": True}
    prim = doc["meshes"][0]["primitives"][0]
    assert set(prim["attributes"]) == {"POSITION", "NORMAL", "COLOR_0"}
    pos_acc = doc["accessors"][prim["attributes"]["POSITION"]]
    assert "min" in pos_acc and "max" in pos_acc
    assert doc["materials"][0]["alphaMode"] == "BLEND"
    assert len(bbytes) > 0 and len(bbytes) % 4 == 0

    # All-empty GLB omits BIN chunk cleanly.
    empty_only = [layers[1]]
    empty_glb = export_glb(empty_only, tmp_path / "empty.glb")
    e_magic, e_ver, _e_len, e_doc, e_bin = _read_glb(empty_glb)
    assert e_magic == 0x46546C67 and e_ver == 2
    assert e_bin == b"" and "buffers" not in e_doc

    # Binary STL exact byte size and outward normals.
    stl_path = export_stl(layers, tmp_path / "out" / "layers.stl")
    stl_bytes = stl_path.read_bytes()
    n_tri = struct.unpack_from("<I", stl_bytes, 80)[0]
    assert n_tri == 12
    assert len(stl_bytes) == 84 + 50 * n_tri
    first_nrm = struct.unpack_from("<fff", stl_bytes, 84)
    assert np.isclose(np.linalg.norm(first_nrm), 1.0, atol=1e-5)

    empty_stl = export_stl(empty_only, tmp_path / "empty.stl")
    empty_bytes = empty_stl.read_bytes()
    assert len(empty_bytes) == 84
    assert struct.unpack_from("<I", empty_bytes, 80)[0] == 0


def test_export_layered_html_offline_and_xss_safe(tmp_path: Path):
    stack = np.zeros((2, 3, 3), dtype=np.float32)
    stack[0, 1, 1] = 1.0
    raw_layers = build_layered_mesh(stack, layer_names=['</script><img src=x onerror="1">', "safe"])
    # Exercise flat_vertices=None fallback on second layer.
    raw_layers[1] = LayerMesh(
        name=raw_layers[1].name,
        vertices=raw_layers[1].vertices,
        faces=raw_layers[1].faces,
        normals=raw_layers[1].normals,
        color=raw_layers[1].color,
        flat_vertices=None,
    )

    title = '<script>alert("xss")&</script>'
    html_path = export_layered_html(raw_layers, title, tmp_path / "viewer" / "index.html")
    text = html_path.read_text(encoding="utf-8")

    # Zero CDN / external dependencies.
    assert "http://" not in text and "https://" not in text
    assert "<script src=" not in text.lower()
    # Escaped title, no raw injected tags.
    assert "<script>alert" not in text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&amp;&lt;/script&gt;" in text
    assert "<img src=x" not in text
    # Controls present.
    assert 'id="btn-rolled"' in text and 'id="btn-flat"' in text
    assert "pointermove" in text and "wheel" in text and "checkbox" in text

    # Embedded JSON parses back cleanly to original layer names.
    m = re.search(r'<script type="application/json" id="layer-data">(.*?)</script>', text, re.S)
    assert m is not None
    decoded = json.loads(m.group(1))
    assert decoded[0]["name"] == '</script><img src=x onerror="1">'
    assert decoded[1]["name"] == "safe"
    assert len(decoded[0]["faces"]) == 2
