"""Unit tests for PhotoCraft LUT/receipt kit, mesh/seam/ownership/8BIMLayr kit, and fast_search.c parity."""
import csv
import importlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import tifffile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "language"))

from kit.mesh import (
    PlacementGuard,
    audit_tifxyz,
    check_ply_topology,
    detect_tile_seams,
    inspect_tiff_layers,
    load_tifxyz,
    project_between_grids,
    shared_ct_chunk_fraction,
    tifxyz_to_pos_npz,
)
from kit.photocraft import (
    LEVELS_64_192_LUT,
    PHOTOCRAFT_CLI_SHA256,
    SCURVE_LUT,
    apply_photocraft_lut,
    extract_support_mask,
    make_paired_plate_and_receipt,
    run_photocraft_cli,
)


def test_photocraft_luts_and_sentinel(tmp_path):
    assert len(LEVELS_64_192_LUT) == 256 and len(SCURVE_LUT) == 256
    assert (int(LEVELS_64_192_LUT[0]), int(LEVELS_64_192_LUT[64]), int(LEVELS_64_192_LUT[128]), int(LEVELS_64_192_LUT[192]), int(LEVELS_64_192_LUT[255])) == (0, 0, 128, 255, 255)
    assert (int(SCURVE_LUT[0]), int(SCURVE_LUT[64]), int(SCURVE_LUT[128]), int(SCURVE_LUT[192]), int(SCURVE_LUT[255])) == (0, 32, 128, 224, 255)

    sample = np.array([[0, 1, 50, 64, 128, 192, 255]], dtype=np.uint8)
    raw_levels = apply_photocraft_lut(sample, mode="levels")
    assert raw_levels.tolist() == [[0, 0, 0, 0, 128, 255, 255]]
    kept_levels = apply_photocraft_lut(sample, mode="levels", preserve_support_sentinel=True)
    assert kept_levels.tolist() == [[0, 1, 1, 1, 128, 255, 255]]
    assert extract_support_mask(sample).tolist() == [[False, True, True, True, True, True, True]]

    plate = tmp_path / "plate.png"
    receipt = tmp_path / "receipt.csv"
    rows = make_paired_plate_and_receipt(sample, sample, plate, receipt, mode="curve", preserve_support_sentinel=True)
    assert plate.is_file() and receipt.is_file()
    assert len(rows) == 2
    assert Image.open(plate).size == (7 * 2 + 8, 1)
    with receipt.open(encoding="utf-8", newline="") as f:
        parsed = list(csv.DictReader(f))
    assert [r["role"] for r in parsed] == ["written", "back"]
    assert parsed[0]["raw_sha256"] == parsed[1]["raw_sha256"]

    fake_cli = tmp_path / "photocraft-cli"
    fake_cli.write_bytes(b"not the pinned binary")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_photocraft_cli(fake_cli, plate, tmp_path / "out.png", expected_sha256=PHOTOCRAFT_CLI_SHA256)


def test_tifxyz_audit_and_conversion(tmp_path):
    folder = tmp_path / "sheet"
    folder.mkdir()
    yy, xx = np.indices((4, 5), dtype=np.float32)
    z = 100.0 + yy * 4.0
    y = 200.0 + yy * 4.0
    x = 300.0 + xx * 4.0
    z[0, 0] = -1.0
    y[0, 0] = -1.0
    x[0, 0] = -1.0
    for name, arr in (("z", z), ("y", y), ("x", x)):
        tifffile.imwrite(folder / f"{name}.tif", arr)
    (folder / "meta.json").write_text(json.dumps({"scale": [0.25, 0.25]}))
    mask = np.full((4, 5), 255, dtype=np.uint8)
    mask[3, 4] = 0
    Image.fromarray(mask).save(folder / "mask.png")

    zyx, meta, valid = load_tifxyz(folder)
    assert zyx.shape == (4, 5, 3)
    assert not valid[0, 0] and not valid[3, 4] and valid[1, 1]
    report = audit_tifxyz(folder)
    assert report["cells_valid"] == 18
    assert report["has_mask_png"] is True

    out_npz = tifxyz_to_pos_npz(folder, tmp_path / "pos.npz", order="xyz")
    npz = np.load(out_npz)
    assert npz["pos"].shape == (4, 5, 3)
    assert str(npz["order"]) == "xyz"
    assert np.isclose(npz["pos"][1, 2, 0], x[1, 2])


def test_ply_topology_check(tmp_path):
    ply = tmp_path / "tri.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "element face 2\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
        "3 0 1 2\n3 2 1 3\n"
    )
    rep = check_ply_topology(ply)
    assert rep["is_manifold"] is True
    assert rep["non_manifold_edges"] == 0
    assert rep["boundary_edges"] == 4


def test_seams_placement_guard_and_tiff_layers():
    # Synthetic image with a stark jump every 192 px
    img = np.zeros((384, 384), dtype=np.uint8)
    img[:, :192] = 20
    img[:, 192:] = 220
    seams = detect_tile_seams(img, tile=384, stride=192)
    assert seams["seam_ratio"] > 50.0

    guard = PlacementGuard()
    guard.register(0, 100, contributor="sheetA", status="direct")
    guard.register(100, 120, contributor="gap1", status="across_gaps")
    guard.register(120, 200, contributor="sheetB", status="direct")
    assert guard.check_span(10, 90)["ok"] is True
    with pytest.raises(ValueError, match="held/unconfirmed"):
        guard.check_span(90, 130)

    guard2 = PlacementGuard()
    guard2.register(0, 120, contributor="sheetA", status="direct")
    guard2.register(100, 200, contributor="sheetB", status="direct")
    with pytest.raises(ValueError, match="multiple unjoined contributors"):
        guard2.check_span(80, 140)

    # Build a synthetic 2-layer 8BIMLayr TIFF tag 37724 (layer 1 visible, layer 2 hidden)
    body = bytearray()
    body += struct.pack(">h", 2)  # 2 layers
    for idx, flags in enumerate((0x00, 0x02)):
        body += struct.pack(">iiiiH", 0, 0, 16, 16, 4)
        for ch in (-1, 0, 1, 2):
            body += struct.pack(">hI", ch, 2)
        body += b"8BIMnorm" + bytes([255, 0, flags, 0]) + struct.pack(">I", 0)
    payload_bytes = 2 * 4 * 2
    tag = (
        b"Adobe Photoshop Document Data Block\x008BIMLayr"
        + struct.pack(">I", len(body) + payload_bytes)
        + bytes(body)
        + (b"\x00" * payload_bytes)
    )
    parsed = inspect_tiff_layers(tag)
    assert parsed["layer_count"] == 2
    assert parsed["visible_layers"] == [1]


def test_adjacent_projection_and_chunk_overlap():
    yy, xx = np.indices((4, 4), dtype=np.float64)
    a = np.stack([100.0 + yy, 100.0 + xx, 100.0 + yy * 0.0], axis=-1)
    b = a + np.array([0.0, 0.0, 1.0])
    proj = project_between_grids(a, b, max_dist_vox=2.0)
    assert proj["matched_fraction"] == 1.0
    assert proj["median_dist_vox"] == 1.0

    chunks = shared_ct_chunk_fraction(a, b, chunk=64)
    assert chunks["jaccard"] == 1.0
    far = a + 500.0
    assert shared_ct_chunk_fraction(a, far, chunk=64)["shared_chunks"] == 0


def test_fast_search_c_parity():
    so_path = ROOT / "language" / "libfast_search.so"
    c_path = ROOT / "language" / "fast_search.c"
    try:
        subprocess.run(
            ["cc", "-O3", "-std=c99", "-shared", "-fPIC", "-o", str(so_path), str(c_path), "-lm"],
            check=True,
        )
        rng = np.random.default_rng(42)
        t = rng.integers(0, 24, size=1200, dtype=np.uint8)
        ab = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
        g = [
            ([[{ab[i]: 0.9, ab[(i + 1) % 24]: 0.1} for i in range(6)]], 0.0, 0),
            ([[{ab[i]: 0.8, ab[(i + 2) % 24]: 0.2} for i in range(6, 11)]], 3.0, 1),
        ]

        import rowsearch as R
        os.environ["HUNT_DISABLE_FAST_SEARCH"] = "1"
        R = importlib.reload(R)
        assert R.FAST is None
        py_res = R.Scorer().group(g, t)

        os.environ.pop("HUNT_DISABLE_FAST_SEARCH", None)
        R = importlib.reload(R)
        assert R.FAST is not None
        c_res = R.Scorer().group(g, t)
        np.testing.assert_allclose(c_res, py_res, atol=1e-5, rtol=1e-5)
    finally:
        if so_path.exists():
            so_path.unlink()
        os.environ.pop("HUNT_DISABLE_FAST_SEARCH", None)
