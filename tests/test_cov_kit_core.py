"""Deterministic offline unit tests covering core kit modules to >= 96%."""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import struct
import sys
import types

import cv2
import numcodecs
import numpy as np
import onnxruntime as rt
from PIL import Image
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = ROOT / "kit"


@pytest.fixture(autouse=True)
def _isolate_sys_state():
    old_path = list(sys.path)
    old_bytecode = sys.dont_write_bytecode
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        yield
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode


def _load_kit_module(rel_path: str, module_name: str | None = None):
    path = KIT_DIR / rel_path
    name = module_name or path.stem
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    if name in sys.modules and Path(getattr(sys.modules[name], "__file__", "")).resolve() == path.resolve():
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_local_zarr_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    alias: str = "demo",
    volume_rel: str = "demo/volumes/scan.zarr",
    level: int = 0,
    um: float = 9.6,
    chunks: tuple[int, int, int] = (128, 128, 128),
    shape: tuple[int, int, int] = (256, 256, 256),
    dtype: str = "|u1",
    compressor: dict | None = None,
    sep: str = ".",
    scope: object = "all-local",
    extra_levels: dict[int, object] | None = None,
    fill_chunks: dict[tuple[int, int, int], np.ndarray] | None = None,
    level_chunks_map: dict[int, dict[tuple[int, int, int], np.ndarray]] | None = None,
) -> tuple[Path, Path]:
    base = tmp_path.resolve()
    base.mkdir(parents=True, exist_ok=True)
    ct_root = base / "ct_root"
    manifest = base / "manifest.json"

    chunks_cfg: dict[str, object] = {str(level): scope}
    if extra_levels:
        for lv, sc in extra_levels.items():
            chunks_cfg[str(lv)] = sc

    reg = {
        alias: {
            "volume": volume_rel,
            "level": level,
            "um": um,
            "public_bucket": True,
            "chunks": chunks_cfg,
        }
    }
    manifest.write_text(json.dumps(reg), encoding="utf-8")

    codec = numcodecs.get_codec(compressor) if compressor else None
    all_level_maps: dict[int, dict[tuple[int, int, int], np.ndarray]] = {
        level: fill_chunks or {}
    }
    if extra_levels:
        for lv in extra_levels:
            all_level_maps.setdefault(lv, {})
    if level_chunks_map:
        for lv, mp in level_chunks_map.items():
            all_level_maps[lv] = mp

    zarray = {
        "zarr_format": 2,
        "order": "C",
        "filters": None,
        "chunks": list(chunks),
        "shape": list(shape),
        "dtype": dtype,
        "compressor": compressor,
        "dimension_separator": sep,
    }

    for lv, ch_map in all_level_maps.items():
        lv_dir = ct_root / volume_rel / str(lv)
        lv_dir.mkdir(parents=True, exist_ok=True)
        (lv_dir / ".zarray").write_text(json.dumps(zarray), encoding="utf-8")
        for coords, arr in ch_map.items():
            key = sep.join(map(str, coords))
            target = lv_dir / key
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = np.ascontiguousarray(arr.astype(dtype)).tobytes()
            target.write_bytes(codec.encode(raw) if codec else raw)

    monkeypatch.setenv("HUNT_CT_PUBLIC", "0")
    monkeypatch.setenv("HUNT_CT_MANIFEST", str(manifest))
    monkeypatch.setenv("HUNT_CT_ROOT", str(ct_root))
    return ct_root, manifest


def _write_packed_sheet(path: Path, h: int, w: int, *, step_vox: float = 8.0, with_dz: bool = True, valid_cols: int | None = None) -> Path:
    yy, xx = np.indices((h, w), dtype=np.float32)
    yx = np.zeros((h, w, 2), dtype=np.float32)
    yx[..., 0] = (140.0 + yy * step_vox) * 8.0
    yx[..., 1] = (140.0 + xx * step_vox) * 8.0
    if valid_cols is not None:
        yx[:, valid_cols:, :] = 0.0
    z = np.full(h, 140.0, dtype=np.float32)
    dz = (np.sin(xx * 0.2) * 4.0).astype(np.float32)
    bits = np.packbits(np.zeros(h * w, dtype=np.uint8))
    payload = dict(yx=yx, z=z, bridged=bits, doubt=bits, turn=np.array(0))
    if with_dz:
        payload["dz"] = dz
    np.savez_compressed(path, **payload)
    return path


# ---------------------------------------------------------------------------
# 1. kit/mesh/*
# ---------------------------------------------------------------------------


def test_mesh_adjacent_full():
    from kit.mesh import project_between_grids, shared_ct_chunk_fraction
    from kit.mesh.adjacent import _valid_points

    pts2d = _valid_points(np.array([[10.0, 20.0, 30.0], [-1.0, 5.0, 5.0]]))
    assert pts2d.shape == (1, 3)

    with pytest.raises(ValueError, match="Expected"):
        _valid_points(np.zeros((4, 4)))

    with pytest.raises(ValueError, match="src_zyx must have shape"):
        project_between_grids(np.zeros((4, 3)), np.ones((4, 3)))

    yy, xx = np.indices((3, 3), dtype=np.float64)
    src = np.stack([50.0 + yy, 60.0 + xx, np.full_like(yy, 70.0)], axis=-1)
    dst = src + np.array([0.0, 0.0, 1.5])
    res = project_between_grids(src, dst, max_dist_vox=2.0)
    assert res["matched_fraction"] == 1.0
    assert res["median_dist_vox"] == 1.5
    assert res["p90_dist_vox"] == 1.5

    empty_src = np.full((2, 2, 3), -1.0)
    res_empty = project_between_grids(empty_src, dst, max_dist_vox=2.0)
    assert res_empty["matched_count"] == 0
    assert res_empty["median_dist_vox"] is None
    assert res_empty["p90_dist_vox"] is None

    with pytest.raises(ValueError, match="chunk must be positive"):
        shared_ct_chunk_fraction(src, dst, chunk=0)

    ov = shared_ct_chunk_fraction(src, dst, chunk=64)
    assert ov["jaccard"] == 1.0
    ov_empty = shared_ct_chunk_fraction(empty_src, dst, chunk=64)
    assert ov_empty["chunks_a"] == 0 and ov_empty["shared_chunks"] == 0


def _make_8bim_tag(n_layers: int = 2, bad_ch_len: bool = False, bad_sig: bool = False, extra_trailer: int = 0) -> bytes:
    body = bytearray()
    body += struct.pack(">h", -n_layers)
    for idx in range(n_layers):
        flags = 0x00 if idx == 0 else 0x02
        body += struct.pack(">iiiiH", 0, 0, 8, 8, 2)
        for ch in (0, 1):
            ch_len = 1 if (bad_ch_len and idx == 0 and ch == 0) else 2
            body += struct.pack(">hI", ch, ch_len)
        sig = b"XXXX" if (bad_sig and idx == 0) else b"8BIM"
        body += sig + b"norm" + bytes([255, 0, flags, 0]) + struct.pack(">I", 0)
    payload_bytes = n_layers * 2 * 2
    total_size = len(body) + payload_bytes + extra_trailer
    return (
        b"Adobe Photoshop Document Data Block\x008BIMLayr"
        + struct.pack(">I", total_size)
        + bytes(body)
        + (b"\x00" * (payload_bytes + extra_trailer))
    )


def test_mesh_seams_ownership_and_tiff_layers(tmp_path: Path):
    from kit.mesh import PlacementGuard, detect_tile_seams, inspect_tiff_layers

    with pytest.raises(ValueError, match="Expected 2D"):
        detect_tile_seams(np.zeros((4, 4, 3), dtype=np.uint8))

    small = np.zeros((16, 16), dtype=np.uint8)
    rep_small = detect_tile_seams(small, tile=384, stride=192)
    assert rep_small["seam_ratio"] == 1.0

    step_img = np.zeros((384, 384), dtype=np.uint8)
    step_img[:192, :] = 10
    step_img[192:, :] = 200
    step_img[:, 192:] += 20
    rep_step = detect_tile_seams(step_img, tile=384, stride=192)
    assert rep_step["border_jump_mean"] > 0

    pure_jump = np.zeros((40, 40), dtype=np.uint8)
    pure_jump[:, 20:] = 100
    rep_inf = detect_tile_seams(pure_jump, tile=40, stride=20)
    assert np.isinf(rep_inf["seam_ratio"])

    guard = PlacementGuard()
    with pytest.raises(ValueError, match="x1 > x0"):
        guard.register(10, 10, contributor="a")
    with pytest.raises(ValueError, match="Unknown status"):
        guard.register(0, 10, contributor="a", status="invalid")

    guard.register(0, 50, contributor="sheetA", status="direct")
    guard.register(50, 60, contributor="gap", status="APART")
    guard.register(60, 100, contributor="sheetB", status="direct")
    assert guard.check_span(5, 45)["contributors"] == ["sheetA"]
    with pytest.raises(ValueError, match="held/unconfirmed"):
        guard.check_span(40, 55)
    guard.register(45, 70, contributor="sheetB", status="unjoined")
    with pytest.raises(ValueError, match="multiple unjoined"):
        guard.check_span(10, 48)

    valid_tag = _make_8bim_tag(2)
    parsed = inspect_tiff_layers(valid_tag)
    assert parsed["layer_count"] == 2 and parsed["visible_layers"] == [1]

    plain_tif = tmp_path / "plain.tif"
    tifffile.imwrite(plain_tif, np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="37724"):
        inspect_tiff_layers(plain_tif)

    layered_tif = tmp_path / "layered.tif"
    tifffile.imwrite(
        layered_tif,
        np.zeros((8, 8), dtype=np.uint8),
        extratags=[(37724, "B", len(valid_tag), valid_tag, True)],
    )
    assert inspect_tiff_layers(layered_tif)["visible_layers"] == [1]

    with pytest.raises(ValueError, match="Missing Adobe Photoshop"):
        inspect_tiff_layers(b"wrong header")
    with pytest.raises(ValueError, match="Truncated 8BIMLayr"):
        inspect_tiff_layers(b"Adobe Photoshop Document Data Block\x008BIMLayr12")
    bad_size = b"Adobe Photoshop Document Data Block\x008BIMLayr" + struct.pack(">Ih", 9999, 1)
    with pytest.raises(ValueError, match="exceeds tag length"):
        inspect_tiff_layers(bad_size)
    with pytest.raises(ValueError, match="Invalid channel length"):
        inspect_tiff_layers(_make_8bim_tag(1, bad_ch_len=True))
    with pytest.raises(ValueError, match="Missing 8BIM signature"):
        inspect_tiff_layers(_make_8bim_tag(1, bad_sig=True))
    with pytest.raises(ValueError, match="Unexpected 8BIMLayr trailer"):
        inspect_tiff_layers(_make_8bim_tag(1, extra_trailer=5))


def test_mesh_tifxyz_and_ply_full(tmp_path: Path):
    from kit.mesh import audit_tifxyz, check_ply_topology, load_tifxyz, tifxyz_to_pos_npz

    empty_dir = tmp_path / "missing_meta"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing meta.json"):
        load_tifxyz(empty_dir)

    (empty_dir / "meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Missing z.tif"):
        load_tifxyz(empty_dir)

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "meta.json").write_text("{}", encoding="utf-8")
    tifffile.imwrite(mismatch_dir / "z.tif", np.ones((3, 3), dtype=np.float32))
    tifffile.imwrite(mismatch_dir / "y.tif", np.ones((3, 4), dtype=np.float32))
    tifffile.imwrite(mismatch_dir / "x.tif", np.ones((3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Mismatched axis shapes"):
        load_tifxyz(mismatch_dir)

    aniso_dir = tmp_path / "aniso"
    aniso_dir.mkdir()
    (aniso_dir / "meta.json").write_text(json.dumps({"scale": [1.0, 1.0]}), encoding="utf-8")
    yy, xx = np.indices((4, 4), dtype=np.float32)
    tifffile.imwrite(aniso_dir / "z.tif", 10.0 + yy * 1.0)
    tifffile.imwrite(aniso_dir / "y.tif", 10.0 + yy * 1.0)
    tifffile.imwrite(aniso_dir / "x.tif", 10.0 + xx * 20.0)
    Image.fromarray(np.full((3, 3), 255, dtype=np.uint8)).save(aniso_dir / "mask.png")
    rep = audit_tifxyz(aniso_dir)
    assert any("mask.png shape" in w for w in rep["warnings"])
    assert any("Anisotropic" in w for w in rep["warnings"])

    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(aniso_dir / "mask.png")
    rep_zero = audit_tifxyz(aniso_dir)
    assert rep_zero["cells_valid"] == 0
    assert "No valid surface cells" in rep_zero["warnings"]

    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(aniso_dir / "mask.png")
    with pytest.raises(ValueError, match="Unsupported coordinate order"):
        tifxyz_to_pos_npz(aniso_dir, tmp_path / "bad.npz", order="yxz")
    npz_zyx = tifxyz_to_pos_npz(aniso_dir, tmp_path / "zyx.npz", order="zyx")
    npz_xyz = tifxyz_to_pos_npz(aniso_dir, tmp_path / "xyz.npz", order="xyz")
    assert np.load(npz_zyx)["pos"].shape == (4, 4, 3)
    assert str(np.load(npz_xyz)["order"]) == "xyz"

    no_hdr = tmp_path / "no_hdr.ply"
    no_hdr.write_text("ply\nformat ascii 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing PLY end_header"):
        check_ply_topology(no_hdr)

    bin_ply = tmp_path / "bin.ply"
    bin_ply.write_bytes(
        b"ply\r\n\r\nformat binary_little_endian 1.0\r\nelement vertex 3\r\nelement face 1\r\nend_header\r\n\x00\x01"
    )
    rep_bin = check_ply_topology(bin_ply)
    assert rep_bin["header_only"] is True and rep_bin["vertices"] == 3

    trunc_ply = tmp_path / "trunc.ply"
    trunc_ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nelement face 1\nend_header\n0 0 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Truncated ASCII PLY"):
        check_ply_topology(trunc_ply)

    complex_ply = tmp_path / "complex.ply"
    complex_ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 5\nelement face 5\nend_header\n"
        "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n"
        "3 0 1 2\n"
        "3 0 1 3\n"
        "3 0 1 4\n"
        "3 0 0 1\n"
        "3 0 1 9\n",
        encoding="utf-8",
    )
    rep_c = check_ply_topology(complex_ply)
    assert rep_c["non_manifold_edges"] == 1
    assert rep_c["degenerate_faces"] == 1
    assert rep_c["bad_index_faces"] == 1
    assert rep_c["is_manifold"] is False


# ---------------------------------------------------------------------------
# 2. kit/photocraft/*
# ---------------------------------------------------------------------------


def test_photocraft_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kit.photocraft import (
        apply_photocraft_lut,
        extract_support_mask,
        make_paired_plate_and_receipt,
        run_photocraft_cli,
    )

    with pytest.raises(ValueError, match="Expected uint8"):
        extract_support_mask(np.zeros((2, 2), dtype=np.float32))
    assert extract_support_mask(np.array([[0, 5]], dtype=np.uint8)).tolist() == [[False, True]]

    with pytest.raises(ValueError, match="uint8 input"):
        apply_photocraft_lut(np.zeros((2, 2), dtype=np.int32))
    with pytest.raises(ValueError, match="Unknown mode"):
        apply_photocraft_lut(np.zeros((2, 2), dtype=np.uint8), mode="gamma")

    arr = np.array([[0, 1, 64, 128, 255]], dtype=np.uint8)
    assert apply_photocraft_lut(arr, mode="levels", preserve_support_sentinel=True)[0, 1] == 1
    assert apply_photocraft_lut(arr, mode="curve")[0, 3] == 128

    with pytest.raises(FileNotFoundError, match="not found"):
        run_photocraft_cli(tmp_path / "missing_cli", tmp_path / "in.png", tmp_path / "out.png")

    cli = tmp_path / "photocraft"
    cli_bytes = b"fake-photocraft-binary"
    cli.write_bytes(cli_bytes)
    sha = hashlib.sha256(cli_bytes).hexdigest()

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_photocraft_cli(cli, tmp_path / "in.png", tmp_path / "out.png", expected_sha256="0" * 64)

    calls = []
    monkeypatch.setattr("subprocess.run", lambda cmd, check: calls.append((cmd, check)))
    inp = tmp_path / "in.png"
    Image.fromarray(arr, mode="L").save(inp)
    out_c = run_photocraft_cli(cli, inp, tmp_path / "sub" / "out_c.png", mode="curve", expected_sha256=sha)
    out_l = run_photocraft_cli(cli, inp, tmp_path / "sub" / "out_l.png", mode="levels", expected_sha256=sha)
    assert out_c.name == "out_c.png" and out_l.name == "out_l.png"
    assert "--curves" in calls[0][0] and "--levels" in calls[1][0]

    with pytest.raises(ValueError, match="Unknown mode"):
        run_photocraft_cli(cli, inp, tmp_path / "out_bad.png", mode="bad", expected_sha256=sha)

    w_png = tmp_path / "w.png"
    b_png = tmp_path / "b.png"
    Image.fromarray(arr, mode="L").save(w_png)
    Image.fromarray(arr[:, ::-1], mode="L").save(b_png)
    rows = make_paired_plate_and_receipt(
        w_png, b_png, tmp_path / "p" / "plate.png", tmp_path / "p" / "rec.csv", mode="levels", preserve_support_sentinel=True
    )
    assert len(rows) == 2 and rows[0]["source"] == str(w_png)

    rows_arr = make_paired_plate_and_receipt(
        arr, arr, tmp_path / "plate2.png", tmp_path / "rec2.csv"
    )
    assert rows_arr[0]["source"] == "written_array"

    with pytest.raises(ValueError, match="Shape mismatch"):
        make_paired_plate_and_receipt(arr, np.zeros((2, 5), dtype=np.uint8), tmp_path / "x.png", tmp_path / "x.csv")


# ---------------------------------------------------------------------------
# 3. kit/letters/letter_rule.py
# ---------------------------------------------------------------------------


def test_letter_rule_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    lr = _load_kit_module("letters/letter_rule.py", "kit.letters.letter_rule")

    with pytest.raises(ValueError, match="no usable support"):
        lr.norm(np.zeros((4, 4), dtype=np.float32), np.zeros((4, 4), dtype=bool))

    with pytest.raises(ValueError, match="Missing B2_f0.onnx"):
        lr.reader(0)

    fake_root = tmp_path / "fake_root"
    model_dir = fake_root / "kit" / "ladder" / "kit"
    model_dir.mkdir(parents=True)
    (model_dir / "B2_f0.onnx").write_bytes(b"onnx-stub")
    (model_dir / "B2_f3.onnx").write_bytes(b"onnx-stub")

    class _FakeSession:
        def __init__(self, mode: str = "pass_beta"):
            self.mode = mode

        def run(self, _out, feed):
            n = len(feed["x"])
            y = np.full((n, 25), 0.01, dtype=np.float32)
            if self.mode == "nan":
                y[0, 0] = np.nan
            elif self.mode == "pass_beta":
                y[:, 1] = 0.85
            elif self.mode == "lucky_beta":
                y[:: 75, 1] = 0.85
            elif self.mode == "iota":
                y[:, lr.LET.index("Ι")] = 0.85
            return [y]

    monkeypatch.setattr(lr, "ROOT", fake_root)
    monkeypatch.setattr(lr, "checked", lambda p, h: p)
    monkeypatch.setattr(lr.rt, "InferenceSession", lambda *a, **kw: _FakeSession("pass_beta"))
    sess = lr.reader(0)
    assert isinstance(sess, _FakeSession)

    img = np.arange(120 * 120, dtype=np.float32).reshape(120, 120) % 200 + 30
    img[0, :] = 0
    scores_only = lr.onemap(sess, img, [(60.0, 60.0, 0.0)], 0.1, False, False, with_support=False)
    assert scores_only.shape == (1, 24)

    scores_sup, sup, mean = lr.onemap(
        sess, img, [(60.0, 60.0, 0.0), (2.0, 2.0, 15.0)], 0.1, True, True, with_support=True
    )
    assert scores_sup.shape == mean.shape == (2, 24)
    assert bool(sup[0]) is True and bool(sup[1]) is False
    assert np.allclose(mean, scores_sup)
    # One placement of 75 sees a letter: the best one says .85, the average next to nothing.
    best, _, mean = lr.onemap(
        _FakeSession("lucky_beta"), img, [(60.0, 60.0, 0.0)], 0.1, False, False, with_support=True
    )
    assert best[0, 1] == pytest.approx(0.85) and mean[0, 1] == pytest.approx((0.85 + 0.74) / 75)

    with pytest.raises(ValueError, match="Non-finite B2 scores"):
        lr.onemap(_FakeSession("nan"), img, [(60.0, 60.0, 0.0)], 0.1, False, False)

    P5 = np.full((2, 5, 24), 0.01, dtype=np.float32)
    P5[:, :, 1] = 0.8
    r_pass = lr.rule(P5)
    assert r_pass["numerical_pass"] is True and r_pass["letter"] == "Β"

    # Cover all decide() branches: numerical_pass, upright_only, symmetric+veto, open, unsupported->provisional
    base_v = lambda let, num, sup=True, avg=None: dict(
        letter=let, share=0.8, second="Γ", second_share=0.1, numerical_pass=num, supported=sup,
        average=dict(letter=avg or let, numerical_pass=num and avg != "-"),
    )
    assert lr.decide({"written": base_v("Β", True), "back": base_v("Γ", False), "mirror": base_v("Γ", False)})["status"] == "numerical_pass"
    assert lr.decide({"written": base_v("Ι", True), "back": base_v("Γ", False), "mirror": base_v("Γ", False)})["status"] == "upright_only"
    assert lr.decide({"written": base_v("Α", True), "back": base_v("Α", True), "mirror": base_v("Α", True)})["status"] == "vetoed"
    assert lr.decide({"written": base_v("Β", False), "back": base_v("Γ", False), "mirror": base_v("Γ", False)})["status"] == "open"
    assert lr.decide({"written": base_v("Β", True, False), "back": base_v("Γ", False), "mirror": base_v("Γ", False)})["status"] == "provisional"
    # The average never changes the status. It only says what the pass rests on.
    for avg, held in ((None, True), ("-", False), ("Ε", False)):
        said = lr.decide({"written": base_v("Β", True, True, avg), "back": base_v("Γ", False), "mirror": base_v("Γ", False)})
        assert said["status"] == "numerical_pass" and said["holds_on_average"] is held
        assert any("best placement" in note for note in said["note"]) is not held
    vetoed = lr.decide({"written": base_v("Α", True), "back": base_v("Α", True), "mirror": base_v("Α", True)})
    assert vetoed["holds_on_average"] is False

    # Build a valid job directory with unique grayscale PNGs for main()
    job_dir = tmp_path / "jobdir"
    job_dir.mkdir()
    rng = np.random.default_rng(12)
    for rdr in ("v3",):
        for face in ("fwd", "rev"):
            for idx, d in enumerate(("+0", "+4")):
                arr = rng.integers(30, 240, size=(120, 120), dtype=np.uint8)
                arr[0, 0] = 40 + idx + (10 if face == "rev" else 0)
                Image.fromarray(arr, mode="L").save(job_dir / f"map__{rdr}__{face}_{d}.png")

    job_path = job_dir / "job.json"
    job_data = {
        "fold": 3,
        "written": "fwd",
        "back": "rev",
        "mirror": False,
        "turn": False,
        "mm": 0.1,
        "maps": {"v3": "map__v3__{face}_{d}.png"},
        "depths": ["+0", "+4"],
        "signs": {
            "s_pt": [60, 60],
            "s_ang": [60, 60, 5.0],
            "s_box": [55, 55, 65, 65],
        },
    }
    job_path.write_text(json.dumps(job_data), encoding="utf-8")
    monkeypatch.delenv("READER", raising=False)

    existing_out = job_dir / "existing.json"
    existing_out.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Use a new output filename"):
        lr.main(job_path, existing_out, provisional=True)

    out_json = job_dir / "scores.json"
    res = lr.main(job_path, out_json, scroll=None, provisional=True)
    assert out_json.is_file() and set(res) == {"s_pt", "s_ang", "s_box"}
    assert res["s_pt"]["written"]["average"]["letter"] == "Β"
    assert res["s_pt"]["written"]["average"]["share"] == pytest.approx(0.85)

    monkeypatch.setattr(lr.cv2, "imread", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="Cannot decode"):
        lr.main(job_path, None, scroll="PHerc9999", provisional=True)

    # Execute __main__ via runpy (triggers clean CLI parser.error exit on missing model/file)
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "letters/letter_rule.py"), str(tmp_path / "missing_job.json"), "--provisional"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT_DIR / "letters/letter_rule.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 4. kit/public_ct.py
# ---------------------------------------------------------------------------


def test_public_ct_local_and_public_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kit import public_ct

    assert public_ct._NoRedirect().redirect_request(None, None, None, None, None, None) is None
    with pytest.raises(ValueError, match="Duplicate key"):
        public_ct._object([("a", 1), ("a", 2)])

    monkeypatch.delenv("HUNT_CT_MANIFEST", raising=False)
    with pytest.raises(PermissionError, match="approved absolute local path"):
        public_ct._external("HUNT_CT_MANIFEST")

    monkeypatch.setenv("HUNT_CT_MANIFEST", str(KIT_DIR / "VOLUMES.json"))
    with pytest.raises(PermissionError, match="outside this checkout"):
        public_ct._external("HUNT_CT_MANIFEST")

    base = tmp_path.resolve()
    manifest = base / "m.json"
    ct_root = base / "ct"
    ct_root.mkdir()
    manifest.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("HUNT_CT_MANIFEST", str(manifest))
    monkeypatch.setenv("HUNT_CT_PUBLIC", "2")
    with pytest.raises(ValueError, match="0 for local or 1"):
        public_ct.ScopedVolume("demo")

    monkeypatch.setenv("HUNT_CT_PUBLIC", "1")
    monkeypatch.setenv("HUNT_CT_ROOT", str(ct_root))
    with pytest.raises(ValueError, match="Choose either"):
        public_ct.ScopedVolume("demo")

    monkeypatch.setenv("HUNT_CT_PUBLIC", "0")
    monkeypatch.setenv("HUNT_CT_MANIFEST", str(ct_root))
    with pytest.raises(ValueError, match="CT scope JSON file"):
        public_ct.ScopedVolume("demo")

    monkeypatch.setenv("HUNT_CT_MANIFEST", str(manifest))
    with pytest.raises(ValueError, match="manifest alias"):
        public_ct.ScopedVolume("bad/alias")
    with pytest.raises(PermissionError, match="absent"):
        public_ct.ScopedVolume("demo")

    def _write_reg(entry: dict):
        manifest.write_text(json.dumps({"demo": entry}), encoding="utf-8")

    _write_reg({"volume": "../bad", "level": 0, "um": 9.6, "chunks": {"0": [[0, 0, 0]]}})
    with pytest.raises(ValueError, match="relative .zarr"):
        public_ct.ScopedVolume("demo")

    _write_reg({"volume": "a/volumes/b.zarr", "level": -1, "um": 9.6, "chunks": {"0": [[0, 0, 0]]}})
    with pytest.raises(ValueError, match="nonnegative integers"):
        public_ct.ScopedVolume("demo")

    _write_reg({"volume": "a/volumes/b.zarr", "level": 0, "um": 0, "chunks": {"0": [[0, 0, 0]]}})
    with pytest.raises(ValueError, match="micrometres"):
        public_ct.ScopedVolume("demo")

    _write_reg({"volume": "a/volumes/b.zarr", "level": 0, "um": 9.6, "chunks": {}})
    with pytest.raises(PermissionError, match="explicit list"):
        public_ct.ScopedVolume("demo")

    monkeypatch.delenv("HUNT_CT_ROOT", raising=False)
    monkeypatch.setenv("HUNT_CT_PUBLIC", "1")
    _write_reg({"volume": "a/volumes/b.zarr", "level": 0, "um": 9.6, "public_bucket": False, "chunks": {"0": [[0, 0, 0]]}})
    with pytest.raises(PermissionError, match="exact public bucket"):
        public_ct.ScopedVolume("demo")

    # Local symlink / metadata validation errors
    monkeypatch.setenv("HUNT_CT_PUBLIC", "0")
    monkeypatch.setenv("HUNT_CT_ROOT", str(ct_root))
    real_lv = base / "real_lv"
    real_lv.mkdir()
    sym_parent = ct_root / "sym/volumes/b.zarr"
    sym_parent.mkdir(parents=True)
    (sym_parent / "0").symlink_to(real_lv)
    _write_reg({"volume": "sym/volumes/b.zarr", "level": 0, "um": 9.6, "chunks": {"0": "all-local"}})
    with pytest.raises(PermissionError, match="without symlinks"):
        public_ct.ScopedVolume("demo")

    lv_dir = ct_root / "a/volumes/b.zarr/0"
    lv_dir.mkdir(parents=True)
    _write_reg({"volume": "a/volumes/b.zarr", "level": 0, "um": 9.6, "chunks": {"0": [[0, 0, 0]]}})

    for bad_z, msg in (
        ({"zarr_format": 3}, "unfiltered C-order Zarr v2"),
        ({"zarr_format": 2, "order": "C", "filters": None, "chunks": [4, 4, 4], "shape": [8, 8, 8], "dimension_separator": "-", "dtype": "|u1", "compressor": None}, "dimension separator"),
        ({"zarr_format": 2, "order": "C", "filters": None, "chunks": [4, 4, 4], "shape": [8, 8, 8], "dimension_separator": ".", "dtype": "<f4", "compressor": None}, "unsigned 8- or 16-bit"),
        ({"zarr_format": 2, "order": "C", "filters": None, "chunks": [4, 4, 4], "shape": [8, 8, 8], "dimension_separator": ".", "dtype": "|u1", "compressor": {"id": "brotli"}}, "Unsupported CT compression"),
    ):
        (lv_dir / ".zarray").write_text(json.dumps(bad_z), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            public_ct.ScopedVolume("demo")

    # Valid local compressed 16-bit volume + authorize/missing chunk checks
    arr16 = (np.arange(64, dtype="<u2").reshape(4, 4, 4) + 10) << 8
    _make_local_zarr_env(
        tmp_path / "u16",
        monkeypatch,
        chunks=(4, 4, 4),
        shape=(8, 8, 8),
        dtype="<u2",
        compressor={"id": "zlib", "level": 1},
        scope=[[0, 0, 0]],
        fill_chunks={(0, 0, 0): arr16},
    )
    vol16 = public_ct.ScopedVolume("demo")
    out8 = vol16.chunk((0, 0, 0))
    assert out8.dtype == np.uint8 and int(out8[0, 0, 0]) == 10
    with pytest.raises(ValueError, match="outside the declared volume"):
        vol16.authorize((5, 0, 0))
    with pytest.raises(PermissionError, match="outside approved whole chunks"):
        vol16.authorize((0, 0, 1))

    # Non-file / symlink chunk path raises PermissionError
    ct_miss, _ = _make_local_zarr_env(
        tmp_path / "missing_chunk",
        monkeypatch,
        chunks=(4, 4, 4),
        shape=(8, 8, 8),
        scope="all-local",
    )
    (ct_miss / "demo/volumes/scan.zarr/0/0.0.0").mkdir(parents=True)
    vol_miss = public_ct.ScopedVolume("demo")
    with pytest.raises(PermissionError, match="local CT file without symlinks"):
        vol_miss.chunk((0, 0, 0))

    # Valid public mode with mocked urllib opener (zero network)
    pub_manifest = base / "pub.json"
    pub_manifest.write_text(
        json.dumps(
            {
                "demo": {
                    "volume": "scroll/volumes/scan.zarr",
                    "level": 0,
                    "um": 8.0,
                    "public_bucket": True,
                    "chunks": {"0": [[0, 0, 0]]},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HUNT_CT_PUBLIC", "1")
    monkeypatch.setenv("HUNT_CT_MANIFEST", str(pub_manifest))
    monkeypatch.delenv("HUNT_CT_ROOT", raising=False)

    zmeta_bytes = json.dumps(
        {
            "zarr_format": 2,
            "order": "C",
            "filters": None,
            "chunks": [4, 4, 4],
            "shape": [4, 4, 4],
            "dtype": "|u1",
            "compressor": None,
        }
    ).encode("utf-8")
    chunk_bytes = np.full((4, 4, 4), 77, dtype=np.uint8).tobytes()

    class _FakeOpener:
        def open(self, url: str, timeout: int = 60):
            if url.endswith(".zarray"):
                return io.BytesIO(zmeta_bytes)
            return io.BytesIO(chunk_bytes)

    monkeypatch.setattr("urllib.request.build_opener", lambda *h: _FakeOpener())
    pub_vol = public_ct.ScopedVolume("demo")
    assert int(pub_vol.chunk((0, 0, 0))[0, 0, 0]) == 77


# ---------------------------------------------------------------------------
# 5. kit/side/sideraw.py & 6. kit/WAY-UP.py
# ---------------------------------------------------------------------------


def test_sideraw_and_way_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sr = _load_kit_module("side/sideraw.py", "sideraw")

    assert sr.verdict(0.1, -0.5) == "open"
    assert sr.verdict(0.1, 0.0) == "fwd"
    assert sr.verdict(-0.1, 0.0) == "rev"
    assert sr.verdict(0.0, 0.5) == "fwd"
    assert sr.verdict(0.0, -0.5) == "rev"
    assert sr.verdict(0.0, 0.0) == "open"

    with pytest.raises(ValueError, match="alias__surface"):
        sr.side(str(tmp_path), "badname")

    _make_local_zarr_env(tmp_path / "wrong_c", monkeypatch, chunks=(64, 64, 64), shape=(128, 128, 128))
    with pytest.raises(ValueError, match="128³ chunks"):
        sr.side(str(tmp_path), "demo__s0")

    # Build a 128^3 chunk with a bright textured papyrus slab around z=64
    zz, yy, xx = np.indices((128, 128, 128), dtype=np.float32)
    slab = np.where(
        (zz >= 60) & (zz <= 68),
        190.0 + 35.0 * np.sin(xx * 1.1) + 10.0 * np.cos(yy * 0.7),
        20.0 + 15.0 * ((zz > 68).astype(np.float32)),
    )
    chunk0 = np.clip(slab, 0, 255).astype(np.uint8)
    _make_local_zarr_env(
        tmp_path / "side_ct",
        monkeypatch,
        chunks=(128, 128, 128),
        shape=(128, 128, 128),
        fill_chunks={(0, 0, 0): chunk0},
    )

    geo = tmp_path / "root" / "geo"
    geo.mkdir(parents=True)

    # 1) ok.sum() < 100 -> None
    np.savez(geo / "demo__tiny.npz", pos_xyz_every4=np.full((6, 6, 3), 64.0, dtype=np.float32), mask=np.ones((24, 24), dtype=np.uint8))
    assert sr.side(str(geo), "demo__tiny") is None

    # 2) ok.sum() >= 100 but sparse checkerboard so M.sum() < 4000 -> None
    chk_mask = np.zeros((64, 64), dtype=np.uint8)
    chk_mask[::8, ::8] = 1  # 8x8 = 64; make 12x12 = 144 isolated every4 points
    chk_m2 = np.zeros((96, 96), dtype=np.uint8)
    chk_m2[0:96:8, 0:96:8] = 1  # 12x12 = 144 points at [::4,::4] with gaps between!
    yy2, xx2 = np.indices((24, 24), dtype=np.float32)
    pos_chk = np.stack([30.0 + xx2 * 2.0, 30.0 + yy2 * 2.0, np.full_like(xx2, 64.0)], axis=-1)
    np.savez(geo / "demo__sparse.npz", pos_xyz_every4=pos_chk, mask=chk_m2)
    assert sr.side(str(geo), "demo__sparse") is None

    # 3) M.sum() >= 4000 but narrow strip so K.sum() < 4 -> None
    m_strip = np.zeros((32, 200), dtype=np.uint8)
    m_strip[4:20, 4:188] = 1  # at ::4 -> 4 x 46 = 184 >= 100; resized x8 -> 32 rows -> eroded < 20x20 tile threshold
    ys, xs = np.indices((8, 50), dtype=np.float32)
    pos_strip = np.stack([25.0 + xs * 1.5, 25.0 + ys * 1.5, np.full_like(xs, 64.0)], axis=-1)
    np.savez(geo / "demo__strip.npz", pos_xyz_every4=pos_strip, mask=m_strip)
    assert sr.side(str(geo), "demo__strip") is None

    # 4) Out-of-bounds surface (near z=2 so z - 20 < 0) -> ValueError
    yb, xb = np.indices((12, 12), dtype=np.float32)
    pos_oob = np.stack([40.0 + xb * 3.0, 40.0 + yb * 3.0, np.full_like(xb, 2.0)], axis=-1)
    np.savez(geo / "demo__oob.npz", pos_xyz_every4=pos_oob, mask=np.ones((48, 48), dtype=np.uint8))
    with pytest.raises(ValueError, match="outside CT volume"):
        sr.side(str(geo), "demo__oob")

    # 5) Full valid surface using pos_xyz (non-every4 branch) inside chunk (0,0,0)
    yf, xf = np.indices((48, 48), dtype=np.float32)
    pos_full = np.stack([35.0 + xf * 1.2, 35.0 + yf * 1.2, np.full_like(xf, 64.0)], axis=-1)
    np.savez(geo / "demo__good.npz", pos_xyz=pos_full, mask=np.ones((48, 48), dtype=np.uint8))
    res = sr.side(str(geo), "demo__good")
    assert res is not None and len(res) == 5 and res[2] >= 4

    # 6) __main__ via runpy (usage exit + actual CSV output for tiny and good)
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "side/sideraw.py")])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT_DIR / "side/sideraw.py"), run_name="__main__")

    out_csv = tmp_path / "side_out.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(KIT_DIR / "side/sideraw.py"),
            str(out_csv),
            str(tmp_path / "root"),
            "demo__tiny",
            str(tmp_path / "root"),
            "demo__good",
        ],
    )
    runpy.run_path(str(KIT_DIR / "side/sideraw.py"), run_name="__main__")
    rows = list(csv.reader(out_csv.open(encoding="utf-8")))
    assert len(rows) == 2 and rows[0][0] == "demo__tiny" and rows[1][0] == "demo__good"

    # WAY-UP.py in-process via runpy
    th = np.linspace(0.2, 1.2, 12)[None, :]
    zz_w = np.linspace(10.0, 50.0, 10)[:, None]
    pw = np.stack(
        [100.0 + 30.0 * np.cos(th).repeat(10, 0), 100.0 + 30.0 * np.sin(th).repeat(10, 0), np.broadcast_to(zz_w, (10, 12))],
        axis=-1,
    )
    way_pos = tmp_path / "way_pos.npz"
    way_ctr = tmp_path / "way_ctr.npy"
    np.savez(way_pos, pos_xyz_every4=pw)
    np.save(way_ctr, np.array([[0.0, 100.0, 100.0], [60.0, 100.0, 100.0]]))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "WAY-UP.py"), str(way_pos), str(way_ctr), "1"])
    runpy.run_path(str(KIT_DIR / "WAY-UP.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 7. kit/faint-ink/*
# ---------------------------------------------------------------------------


def test_faint_ink_recipe_fasttreat_stepcut_tune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    recipe = _load_kit_module("faint-ink/recipe.py", "recipe")
    ft = _load_kit_module("faint-ink/fasttreat.py", "fasttreat")
    sc = _load_kit_module("faint-ink/stepcut.py", "stepcut")
    tn = _load_kit_module("faint-ink/tune.py", "tune")

    rng = np.random.default_rng(99)
    shape = (80, 80)
    b3 = rng.integers(35, 75, size=shape, dtype=np.uint8)
    b5 = rng.integers(35, 75, size=shape, dtype=np.uint8)
    a3 = b3.copy()
    a5 = b5.copy()
    a3[20:45, 30:36] = 252
    a5[20:45, 30:36] = 252
    a3[0, :] = 0
    b3[0, :] = 0

    r_out = recipe.treat(a3, a5, b3, b5)
    assert len(r_out) == 2 and r_out[0]["ink"].any()

    q_out, t_out = ft.three(a3, a5, b3, b5)
    assert np.allclose(r_out[0]["z"], q_out[0]["z"], atol=1e-4)
    assert t_out["P"].shape == shape

    # Cover large-image tiled flines(H*W >= 4e6) branch cleanly with lightweight stub on recipe.lines
    big_p = np.zeros((2000, 2002), dtype=bool)
    big_p[1200:1300, 1200:1300] = True
    big_z = np.where(big_p, 2.0, 0.0).astype(np.float32)
    orig_lines = recipe.lines
    monkeypatch.setattr(recipe, "lines", lambda z_sub, p_sub: np.where(p_sub, z_sub + 1.0, -9.0).astype(np.float32))
    tiled = ft.flines(big_z, big_p, T=1024, m=32)
    assert float(tiled[1250, 1250]) == 3.0 and float(tiled[10, 10]) == -9.0
    monkeypatch.setattr(recipe, "lines", orig_lines)

    # fasttreat __main__ usage error + valid execution
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "faint-ink/fasttreat.py")])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT_DIR / "faint-ink/fasttreat.py"), run_name="__main__")

    p_paths = []
    for name, arr in (("v3w", a3[:36, :36]), ("v5w", a5[:36, :36]), ("v3b", b3[:36, :36]), ("v5b", b5[:36, :36])):
        p = tmp_path / f"demo__{name}.png"
        cv2.imwrite(str(p), arr)
        p_paths.append(str(p))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "faint-ink/fasttreat.py"), *p_paths])
    runpy.run_path(str(KIT_DIR / "faint-ink/fasttreat.py"), run_name="__main__")

    # stepcut: empty return, high-ground skip, and structured row signal
    assert sc.run(np.zeros((40, 40), dtype=np.uint8), 0.1, shuffles=2)["cut"] is None
    saturated = np.full((60, 60), 245, dtype=np.uint8)
    assert sc.run(saturated, 0.1, shuffles=2)["cut"] is None

    row_map = rng.integers(20, 45, size=(80, 80), dtype=np.uint8)
    for y in range(10, 75, 16):
        row_map[y : y + 3, 8:72] = 245
    sc_res = sc.run(row_map, 0.35, shuffles=1, steps=np.array([5.4, 5.8]))
    assert sc_res["cut"] is not None and np.isfinite(sc_res["step"])

    # tune error branches & full CLI runs (both tall and wide layouts + rows)
    with pytest.raises(SystemExit):
        tn.tune([str(tmp_path / "nonexistent.png")] * 4)
    with pytest.raises(SystemExit):
        tn.tune([np.ones((20, 20), dtype=np.uint8), np.ones((25, 20), dtype=np.uint8), np.ones((20, 20), dtype=np.uint8), np.ones((20, 20), dtype=np.uint8)])
    with pytest.raises(SystemExit):
        tn.main(["only_one.png"])

    # Too small papyrus (< 0.6 cm^2)
    with pytest.raises(SystemExit):
        tn.main([*p_paths, f"out={tmp_path / 't_small'}", "mm=0.01"])

    # Valid > 0.6 cm^2 maps (110x110 at mm=0.12 -> ~1.4 cm^2)
    t_files = []
    for nm, base_arr in (("v3_w", a3), ("v5_w", a5), ("v3_b", b3), ("v5_b", b5)):
        big = cv2.resize(base_arr, (110, 110), interpolation=cv2.INTER_NEAREST)
        fp = tmp_path / f"surf__{nm}.png"
        cv2.imwrite(str(fp), big)
        t_files.append(str(fp))

    with pytest.raises(SystemExit):
        tn.main([*t_files, f"out={tmp_path / 't_empty'}", "mm=0.12", "y0=0", "y1=0.05"])

    out_tall = tmp_path / "t_tall"
    tn.main([*t_files, f"out={out_tall}", "name=tall", "mm=0.12", "mirror", "turn", "x0=2", "x1=11", "y0=2", "y1=11", "rows", "shuffles=1"])
    assert (out_tall / "tall__cutoffs.png").is_file()
    assert (out_tall / "tall__marks.csv").is_file()
    assert (out_tall / "tall__numbers.json").is_file()

    # Wide layout (width >= 2.2 * height) via __main__ runpy
    w_files = []
    for i, fp in enumerate(t_files):
        wide = cv2.resize(cv2.imread(fp, 0), (240, 80), interpolation=cv2.INTER_NEAREST)
        wp = tmp_path / f"wide_{i}.png"
        cv2.imwrite(str(wp), wide)
        w_files.append(str(wp))
    out_wide = tmp_path / "t_wide"
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "faint-ink/tune.py"), *w_files, f"out={out_wide}", "name=wide", "mm=0.12"])
    runpy.run_path(str(KIT_DIR / "faint-ink/tune.py"), run_name="__main__")
    assert (out_wide / "wide__cutoffs.png").is_file()


# ---------------------------------------------------------------------------
# 8. kit/bend-kit/*
# ---------------------------------------------------------------------------


def test_bend_kit_all_eight_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    flat = _load_kit_module("bend-kit/flat.py", "flat")
    spec_mod = _load_kit_module("bend-kit/spec.py", "spec")
    df = _load_kit_module("bend-kit/dirfield.py", "dirfield")
    slope = _load_kit_module("bend-kit/slope.py", "slope")
    bend = _load_kit_module("bend-kit/bend.py", "bend")
    bk = _load_kit_module("bend-kit/bendkit.py", "bendkit")

    # 1. flat.py (with and without dz)
    p_dz = _write_packed_sheet(tmp_path / "s_dz.npz", 20, 20, with_dz=True)
    p_nodz = _write_packed_sheet(tmp_path / "s_nodz.npz", 20, 20, with_dz=False)
    V, ok, br, db, tr = flat.read(p_dz)
    assert V.shape == (20, 20, 3) and ok.all() and not br.any() and not db.any() and int(tr) == 0
    V2, ok2 = flat.read(p_nodz)[:2]
    nrm_v, val = flat.nrm(np.nan_to_num(V2), ok2)
    assert nrm_v.shape == (20, 20, 3) and val[5, 5] and not val[0, 0]

    # 2. spec.py (with uncovered zero region and covered striped region)
    yy, xx = np.indices((96, 128), dtype=np.float32)
    stripes = (140.0 + 60.0 * np.sin(yy * 0.8)).astype(np.float32)
    stripes[:, :64] = 0.0
    sp_o, sp_a = spec_mod.spec(stripes)
    assert sp_o.shape == (3, 4, 90) and sp_a[1, 3] > 0.5 and sp_a[1, 0] == 0.0

    # 3. dirfield.py + __main__
    ang_bins = np.arange(90, dtype=np.float32)
    peak0 = np.exp(-0.5 * ((ang_bins - 45.0) / 3.0) ** 2)
    peak90 = np.exp(-0.5 * ((ang_bins - 0.0) / 3.0) ** 2) + np.exp(-0.5 * ((ang_bins - 89.0) / 3.0) ** 2)
    hist = np.broadcast_to((1.0 + 5.0 * peak0 + 3.0 * peak90)[None, None, :], (4, 4, 90)).copy().astype(np.float32)
    a_est, cl_est = df.est(hist, 0, sg=0.0)
    a_pr, _ = df.est(hist, 0, sg=1.0, prior=a_est)
    assert a_est.shape == (4, 4) and (cl_est > 0.2).all() and a_pr.shape == (4, 4)
    # Fibres at a known angle are read back for even and odd search widths. bend.py uses 7.
    for lean in (-11.3, 0.0, 3.5):
        for c in (0, 90):
            off = (2 * ang_bins - 89 - lean - c + 90) % 180 - 90
            known = np.broadcast_to(1 + 6 * np.exp(-0.5 * (off / 4) ** 2), (4, 4, 90)).astype("f4")
            for width in (6, 7, 24):
                read = df.est(known, c, R=width, prior=np.full((4, 4), lean + 0.6))[0]
                assert np.abs(read - lean).max() < 0.05

    d1 = tmp_path / "d1.npz"
    d2 = tmp_path / "d2.npz"
    rng = np.random.default_rng(5)
    np.savez(d1, hist=hist + rng.uniform(0, 0.1, hist.shape).astype(np.float32), area=np.ones((4, 4), dtype=np.float32))
    np.savez(d2, hist=hist + rng.uniform(0, 0.1, hist.shape).astype(np.float32), area=np.ones((4, 4), dtype=np.float32))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/dirfield.py"), str(d1), str(d2)])
    runpy.run_path(str(KIT_DIR / "bend-kit/dirfield.py"), run_name="__main__")

    # 4. slope.py (samp edge cases, Store LRU + error, lines(), one(), and __main__)
    _make_local_zarr_env(
        tmp_path / "bad_slope_ct",
        monkeypatch,
        chunks=(64, 64, 64),
        shape=(128, 128, 128),
        extra_levels={2: "all-local"},
    )
    with pytest.raises(ValueError, match="128³ chunks"):
        slope.Store("demo", 4)

    zz, yy3, xx3 = np.indices((128, 128, 128), dtype=np.float32)
    tex_chunk = np.clip(130.0 + 50.0 * np.sin(yy3 * 0.9) + 30.0 * np.cos(xx3 * 0.8), 1, 255).astype(np.uint8)
    tex_chunk[0, 0, 0] = 0
    _make_local_zarr_env(
        tmp_path / "slope_ct",
        monkeypatch,
        chunks=(128, 128, 128),
        shape=(256, 256, 256),
        extra_levels={2: "all-local"},
        level_chunks_map={2: {(0, 0, 0): tex_chunk, (0, 0, 1): tex_chunk}},
    )
    st = slope.Store("demo", cap=1)
    assert len(st.many([(0, 0, 0)])) == 1
    assert len(st.many([(0, 0, 1)])) == 1
    assert len(st.c) == 1  # evicted (0,0,0)

    # samp direct branch coverage (NaN, out-of-bounds, ix=-1, zero voxel, valid voxel)
    pts_s = np.array([[np.nan, 0.0, 0.0], [-50.0, 0.0, 0.0], [10.0, 10.0, 140.0], [0.0, 0.0, 0.0], [20.5, 20.5, 20.5]], dtype=np.float64)
    ix_s = np.array([[[0, -1]]], dtype=np.int32)
    lo_s = np.array([0, 0, 0], dtype=np.int64)
    out_s = np.zeros(len(pts_s), dtype=np.float32)
    slope.samp(pts_s, ix_s, lo_s, tex_chunk[None], out_s)
    assert out_s[0] == 0.0 and out_s[4] > 0.0

    mag_big, ang_big, g_big = slope.lines(stripes[:, 64:] + 20.0)
    assert mag_big.shape == (96, 64) and g_big.sum() > 100
    mag_sm, _, g_sm = slope.lines(np.ones((10, 10), dtype=np.float32))
    assert g_sm.sum() <= 100 and mag_sm.shape == (10, 10)

    # Sheet with an empty 256-col tail to cover `if not k.any(): continue` in slope.one, plus compact sheet for __main__
    wide_pos = _write_packed_sheet(tmp_path / "wide_pos.npz", 18, 270, valid_cols=18)
    O_w, A_w, D_w = slope.one(wide_pos, st, 2, st.z.um)
    assert O_w.shape[0] == 2 and A_w.shape == O_w.shape[:2] and D_w.shape[-1] == 3

    flat_dir = tmp_path / "flat_sheets"
    dir_out = tmp_path / "dir_out"
    flat_dir.mkdir()
    dir_out.mkdir()
    (flat_dir / "SHEETS.csv").write_text("sheet,papyrus_cm2\nsc_j1,14.2\nsc_j2,9.0\n", encoding="utf-8")
    _write_packed_sheet(flat_dir / "sc_j1_pos.npz", 48, 48)
    _write_packed_sheet(flat_dir / "sc_j2_pos.npz", 18, 18)
    np.savez_compressed(
        dir_out / "sc_j1_dir.npz",
        hist=np.broadcast_to(hist[:3, :3], (3, 3, 90)).copy(),
        area=np.ones((3, 3), dtype=np.float32),
        cell=16,
        um=9.6,
        step=8,
    )
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/slope.py"), "demo", str(flat_dir), str(dir_out), "all"])
    runpy.run_path(str(KIT_DIR / "bend-kit/slope.py"), run_name="__main__")
    assert (dir_out / "sc_j2_dir.npz").is_file()

    # 5. bend.py (make + __main__ with and without filter)
    (dir_out / "sc_j2_dir.npz").unlink()
    bend_out = tmp_path / "bend_out"
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/bend.py"), str(flat_dir), str(dir_out), str(bend_out)])
    runpy.run_path(str(KIT_DIR / "bend-kit/bend.py"), run_name="__main__")
    assert (bend_out / "sc_j1_bend.npz").is_file() and (bend_out / "BEND.csv").is_file()

    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/bend.py"), str(flat_dir), str(dir_out), str(bend_out), "j1"])
    runpy.run_path(str(KIT_DIR / "bend-kit/bend.py"), run_name="__main__")
    assert (bend_out / "BEND-some.csv").is_file()

    # 6. bendkit.py (_fill with/without NaNs, Bend methods, and __main__)
    assert np.allclose(bk._fill(np.ones((3, 3), dtype=np.float32)), 1.0)
    nan_arr = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    assert np.isfinite(bk._fill(nan_arr)).all()

    b_obj = bk.Bend(bend_out / "sc_j1_bend.npz")
    al, dn = b_obj.at(16.0, 16.0)
    assert np.isfinite(al) and np.isfinite(dn)
    assert np.isfinite(b_obj.slope(16.0, 16.0))
    assert np.isfinite(b_obj.lean(16.0, 16.0))
    assert np.isfinite(b_obj.clear(16.0, 16.0))
    sa, sd = b_obj.stretch(16.0, 16.0)
    assert np.isfinite(sa) and np.isfinite(sd)
    rx, ry = b_obj.row(16.0, 16.0, length=1.0, step=0.5)
    assert len(rx) == len(ry) == 5

    map_png = tmp_path / "map_in.png"
    out_straight = tmp_path / "map_straight.png"
    cv2.imwrite(str(map_png), np.full((96, 96), 180, dtype=np.uint8))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/bendkit.py"), str(bend_out / "sc_j1_bend.npz"), str(map_png), str(out_straight)])
    runpy.run_path(str(KIT_DIR / "bend-kit/bendkit.py"), run_name="__main__")
    assert out_straight.is_file()

    # 7. flatter.py via runpy (empty error + valid BEND_DIR)
    monkeypatch.setenv("BEND_DIR", str(tmp_path / "empty_bend"))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/flatter.py"), "demo", str(flat_dir)])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT_DIR / "bend-kit/flatter.py"), run_name="__main__")

    monkeypatch.setenv("BEND_DIR", str(bend_out))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "bend-kit/flatter.py"), "demo", str(flat_dir), "verbose"])
    runpy.run_path(str(KIT_DIR / "bend-kit/flatter.py"), run_name="__main__")
    assert (bend_out / "FLATTER.csv").is_file()

    # 8. rowtest.py via runpy (target bend + two draw bend npzs covering pad, resize, and mirror-concat branches)
    def _save_synth_bend(path: Path, h_b: int, w_b: int, mm_cell: float = 1.2):
        r_idx = np.arange(h_b, dtype=np.float32)[:, None] * mm_cell
        c_idx = np.arange(w_b, dtype=np.float32)[None, :]
        down = r_idx + 0.15 * np.sin(c_idx * 0.3).astype(np.float32)
        down[0, 0] = np.nan
        np.savez(path, down=down, mm_per_cell=np.float32(mm_cell))

    target_bend = tmp_path / "target_bend.npz"
    draw_pad = tmp_path / "draw_pad.npz"
    draw_rsz = tmp_path / "draw_rsz.npz"
    _save_synth_bend(target_bend, 20, 20, 1.2)
    _save_synth_bend(draw_pad, 12, 32, 1.2)  # 12*2 > 20 (pad) and 32 < 2*20 (while concat)
    _save_synth_bend(draw_rsz, 9, 42, 1.2)   # 9*2 <= 20 (resize) and 42 >= 2*20

    rt_img = tmp_path / "row_map.png"
    im_arr = np.full((128, 160), 110, dtype=np.uint8)
    for y in range(12, 120, 16):
        im_arr[y : y + 3, :] = 240
    cv2.imwrite(str(rt_img), im_arr)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(KIT_DIR / "bend-kit/rowtest.py"),
            str(rt_img),
            str(target_bend),
            str(draw_pad),
            str(draw_rsz),
            "-L",
            "2.0",
        ],
    )
    runpy.run_path(str(KIT_DIR / "bend-kit/rowtest.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 9. kit/layers/*
# ---------------------------------------------------------------------------


def test_layers_and_onelayer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ly = _load_kit_module("layers/layers.py", "layers")

    # Empty BL -> 'nothing to follow' / 'nothing'
    empty_bl = np.zeros((10, 10, len(ly.D)), dtype=np.float32)
    j0, _, _, _ = ly.judge(empty_bl, thr=50.0)
    a0, _, _, _ = ly.alone(empty_bl, thr=50.0)
    assert j0["verdict"] == "nothing to follow" and a0["verdict"] == "nothing"

    # Single clean layer + an overly thick secondary run (exercises thick skip in tie())
    one_bl = np.full((16, 16, len(ly.D)), 10.0, dtype=np.float32)
    one_bl[:, :, 35:40] = 220.0
    one_bl[:, :, 5:26] = 220.0  # thickness 21 > thick=16
    j1, _, _, _ = ly.judge(one_bl)
    a1, _, _, _ = ly.alone(one_bl)
    assert j1["verdict"] == "one layer" and a1["verdict"] == "one layer"

    # Two overlapping sheets ramping 1 voxel/col across mid=37 (thickness 8 -> 7/8 >= 0.7 overlap) -> 'jump' in judge() & switch()
    jump_bl = np.full((20, 28, len(ly.D)), 8.0, dtype=np.float32)
    for c in range(28):
        shift = max(0, min(14, c - 6))
        s_a = 34 - shift
        s_b = 50 - shift
        jump_bl[:, c, s_a : s_a + 8] = 230.0
        jump_bl[:, c, s_b : s_b + 8] = 230.0
    jj, Lj, _, _ = ly.judge(jump_bl, thr=100.0)
    assert jj["verdict"] == "jump" and len(jj["jumps"]) >= 1

    aj, La, s1, e1 = ly.alone(jump_bl, thr=100.0)
    assert aj["verdict"] == "broken"
    sw_jump = ly.switch(jump_bl, La, s1, e1, thr=100.0)
    assert any(row[2] == "jump" for row in sw_jump)
    sw_short = ly.switch(jump_bl, La, s1, e1, thr=100.0, far=1)
    assert any(row[2] == "too little" for row in sw_short)

    # Geometry helpers: smooth, normals, led, sample (including out-of-bounds skip), Scan.box
    yy, xx = np.indices((6, 10), dtype=np.float32)
    surf = np.stack([np.full_like(yy, 64.0), 50.0 + yy * 2.0, 50.0 + xx * 2.0], axis=-1)
    sm = ly.smooth(surf)
    nm = ly.normals(sm)
    shifted = ly.led(sm, nm, by=8.0, mid=5.0, width=3.0)
    assert shifted.shape == (6, 10, 3)

    # Out-of-bounds sample point exercises line 50 continue
    oob_out = ly.sample(np.ones((8, 8, 8), dtype=np.uint8), np.full((1, 1, 3), -100.0, dtype=np.float32), np.ones((1, 1, 3), dtype=np.float32), ly.D)
    assert float(oob_out.sum()) == 0.0

    zz, _, _ = np.indices((128, 128, 128), dtype=np.float32)
    # Put bright papyrus on the negative-z side of z=64 (around z=58) so onelayer.py triggers BL[..., ::-1] flip!
    ct_chunk = np.where((zz >= 56) & (zz <= 61), 220, 15).astype(np.uint8)
    _make_local_zarr_env(
        tmp_path / "layer_ct",
        monkeypatch,
        chunks=(128, 128, 128),
        shape=(128, 128, 128),
        fill_chunks={(0, 0, 0): ct_chunk},
    )
    scan = ly.Scan("demo")
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        with pytest.raises(ValueError, match="No supported positions"):
            scan.box(np.empty((0, 3), dtype=np.float32), 10, pool)
        with pytest.raises(ValueError, match="extends outside"):
            scan.box(np.array([[5.0, 50.0, 50.0]], dtype=np.float32), 10, pool)
        buf, off, nk = scan.box(sm.reshape(-1, 3), 40, pool)
        assert nk == 1 and buf.shape == (128, 128, 128)
    bl = ly.block(buf, off, sm, nm, F=2)
    assert bl.shape[2] == len(ly.D)

    # onelayer.py via runpy: 1) pitch mismatch error, 2) yx format + PNG output, 3) pos_xyz_every4 format with hole
    bad_pitch = tmp_path / "bad_pitch.npz"
    np.savez(bad_pitch, um=np.float32(5.0))
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "layers/onelayer.py"), str(bad_pitch), "demo", "0,1,0,1"])
    with pytest.raises(ValueError, match="Geometry pitch differs"):
        runpy.run_path(str(KIT_DIR / "layers/onelayer.py"), run_name="__main__")

    yx_pos = tmp_path / "yx_pos.npz"
    yx_grid = np.stack([(50.0 + yy * 2.0) * 8.0, (50.0 + xx * 2.0) * 8.0], axis=-1).astype(np.float32)
    np.savez(yx_pos, yx=yx_grid, z=np.full(6, 64.0, dtype=np.float32), dz=np.zeros((6, 10), dtype=np.float32))
    out_cuts = tmp_path / "cuts.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(KIT_DIR / "layers/onelayer.py"), str(yx_pos), "demo", "0,2,0,2", str(out_cuts)],
    )
    runpy.run_path(str(KIT_DIR / "layers/onelayer.py"), run_name="__main__")
    assert out_cuts.is_file()

    ev4_pos = tmp_path / "ev4_pos.npz"
    xyz_ev4 = surf[..., ::-1].copy()
    mask_ev4 = np.ones((24, 40), dtype=np.uint8)
    mask_ev4[0, 0] = 0  # leaves one invalid cell so distance_transform_edt fill executes
    np.savez(ev4_pos, pos_xyz_every4=xyz_ev4, mask=mask_ev4)
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "layers/onelayer.py"), str(ev4_pos), "demo", "0,5,0,5"])
    runpy.run_path(str(KIT_DIR / "layers/onelayer.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 10. kit/letter-reader-kit/*
# ---------------------------------------------------------------------------


def test_letter_reader_linespacing_nearby_oneway_surface(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ls = _load_kit_module("letter-reader-kit/linespacing.py", "linespacing")
    nb_mod = _load_kit_module("letter-reader-kit/nearby.py", "nearby")
    ow = _load_kit_module("letter-reader-kit/oneway.py", "oneway")
    sf = _load_kit_module("letter-reader-kit/surface.py", "surface")

    # 1. linespacing.py (short skip + blank mix + >=330px tall periodic rows + load resize/turn + __main__)
    short_s = ls.strips(np.full((100, 39 * 8), 150, dtype=np.uint8))
    assert np.allclose(ls.curve(short_s), 0.0)
    blank_s = np.full((8, 100), np.nan)
    assert ls.mix(blank_s, np.random.default_rng(0)) is blank_s

    tall_map = np.full((380, 39 * 10), 40, dtype=np.uint8)
    for y in range(20, 370, 130):
        tall_map[y : y + 12, :] = 240
    f3_p = tmp_path / "ls_f3.png"
    f5_p = tmp_path / "ls_f5.png"
    cv2.imwrite(str(f3_p), tall_map)
    cv2.imwrite(str(f5_p), cv2.resize(tall_map, (39 * 10, 370)))
    loaded = ls.load(str(f3_p), str(f5_p), 0.042, turn=True)
    assert loaded.shape[0] > 380

    cv2.imwrite(str(f5_p), tall_map)
    monkeypatch.setattr(
        sys,
        "argv",
        [str(KIT_DIR / "letter-reader-kit/linespacing.py"), "0.0384", str(f3_p), str(f5_p), str(f3_p), str(f5_p), "turn", "halves", "n=4", "x0=0", "x1=15"],
    )
    runpy.run_path(str(KIT_DIR / "letter-reader-kit/linespacing.py"), run_name="__main__")

    # 2. nearby.py (small blob skip + valid stroke + old mask + __main__ with in-process executor)
    w_img = np.full((80, 80), 40, dtype=np.uint8)
    w_img[5:7, 5:7] = 240      # < 0.5 mm^2 -> skipped
    w_img[20:42, 30:35] = 240  # 22 x 5 px at mm=0.1 -> ~1.1 mm^2, width ~0.5 mm, len ~2.1 mm -> valid stroke!
    b_img = np.full((80, 80), 40, dtype=np.uint8)
    b_img[25:30, 30:35] = 160
    v3w_p, v5w_p, v3b_p, v5b_p = [tmp_path / f"nb_{k}.png" for k in ("v3w", "v5w", "v3b", "v5b")]
    cv2.imwrite(str(v3w_p), cv2.resize(w_img, (78, 80)))  # triggers resize to match v5w
    cv2.imwrite(str(v5w_p), w_img)
    cv2.imwrite(str(v3b_p), b_img)
    cv2.imwrite(str(v5b_p), b_img)
    old_npz = tmp_path / "old_mask.npz"
    old_m = np.zeros((80, 80), dtype=np.uint8)
    old_m[0:5, 0:5] = 1
    np.savez(old_npz, start=old_m)

    items_nb = [
        {
            "key": "s1",
            "v3w": str(v3w_p),
            "v5w": str(v5w_p),
            "v3b": str(v3b_p),
            "v5b": str(v5b_p),
            "old": str(old_npz),
            "mm": 0.1,
        }
    ]
    nb_res = nb_mod.one(items_nb[0])
    assert nb_res["strokes_written"] == 1 and nb_res["through"] > 0

    nb_in = tmp_path / "nb_items.json"
    nb_out = tmp_path / "nb_out.json"
    nb_in.write_text(json.dumps(items_nb), encoding="utf-8")
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "letter-reader-kit/nearby.py"), str(nb_in), str(nb_out)])
    runpy.run_path(str(KIT_DIR / "letter-reader-kit/nearby.py"), run_name="__main__")
    assert json.loads(nb_out.read_text(encoding="utf-8"))[0]["strokes_written"] == 1

    # 3. oneway.py (chance([]), nms suppression, count, and __main__)
    assert ow.chance([]) == 1.0
    r_arr = np.array(
        [
            [0, 0, 0, 10, 10, ow.ASY[0], 950],
            [0, 0, 0, 12, 12, ow.ASY[1], 920],  # suppressed by NMS (within d=30)
            [0, 0, 0, 80, 80, ow.ASY[2], 940],
            [0, 1, 0, 20, 20, ow.ASY[0], 930],
        ],
        dtype=np.int32,
    )
    ow_f1 = tmp_path / "surfA__fwd.npz"
    ow_f2 = tmp_path / "surfB__rev.npz"
    np.savez(ow_f1, R=r_arr)
    np.savez(ow_f2, R=r_arr[:1])
    ow_out = tmp_path / "ow_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(KIT_DIR / "letter-reader-kit/oneway.py"), str(ow_out), f"grp={tmp_path / 'surf*.npz'}"],
    )
    runpy.run_path(str(KIT_DIR / "letter-reader-kit/oneway.py"), run_name="__main__")
    ow_data = json.loads(ow_out.read_text(encoding="utf-8"))
    assert ow_data["grp"]["real"] == 3 and ow_data["grp"]["mirrored"] == 1

    # 4. surface.py (draw, names with mocked ONNX session, edges, and __main__ for all 3 subcommands)
    s_img = np.full((80, 80), 60, dtype=np.uint8)
    s_img[:10, :15] = 245  # edge-touching stroke (>= 0.3 mm^2 at mm=0.1)
    s_p1 = tmp_path / "sf_1.png"
    s_p2 = tmp_path / "sf_2.png"
    cv2.imwrite(str(s_p1), cv2.resize(s_img, (76, 80)))
    cv2.imwrite(str(s_p2), s_img)
    sf_items = [
        {"key": "k1", "v3w": str(s_p1), "v5w": str(s_p2), "mirror": True, "mm": 0.1, "boxes": {"b1": [20, 20, 45, 45]}},
        {"key": "k2", "v3w": str(s_p2), "v5w": str(s_p2), "mirror": False, "mm": 0.1, "boxes": {}},
        {"key": "k3", "v3w": str(s_p2), "v5w": str(s_p2), "mirror": False, "mm": 0.1},
    ]
    sf_json = tmp_path / "sf_items.json"
    sf_json.write_text(json.dumps(sf_items), encoding="utf-8")

    class _FakeSurfSess:
        def run(self, _out, feed):
            n = len(feed["x"])
            out = np.full((n, 25), 0.01, dtype=np.float32)
            out[:, 0] = 0.82
            return [out]

    monkeypatch.setattr(rt, "InferenceSession", lambda *a, **kw: _FakeSurfSess())

    draw_png = tmp_path / "sf_draw.png"
    names_json = tmp_path / "sf_names.json"
    edges_csv = tmp_path / "sf_edges.csv"

    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "letter-reader-kit/surface.py"), "draw", str(sf_json), str(draw_png), "2", "1.2"])
    runpy.run_path(str(KIT_DIR / "letter-reader-kit/surface.py"), run_name="__main__")
    assert draw_png.is_file()

    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "letter-reader-kit/surface.py"), "names", str(sf_json), str(names_json)])
    runpy.run_path(str(KIT_DIR / "letter-reader-kit/surface.py"), run_name="__main__")
    parsed_names = json.loads(names_json.read_text(encoding="utf-8"))
    assert parsed_names["k1|b1|right way"]["passes_at_this_depth"] is True

    sf.edges(sf_items, out=None)
    monkeypatch.setattr(sys, "argv", [str(KIT_DIR / "letter-reader-kit/surface.py"), "edges", str(sf_json), str(edges_csv)])
    runpy.run_path(str(KIT_DIR / "letter-reader-kit/surface.py"), run_name="__main__")
    assert edges_csv.is_file()


def test_net2_with_minimal_jax_numpy_shim(monkeypatch: pytest.MonkeyPatch):
    """Minimal sys.modules shim mapping jax/jax.numpy to numpy ONLY for testing net2.py."""

    def _conv_nhwc_hwio(x: np.ndarray, w: np.ndarray, strides: tuple[int, int], padding: str, dimension_numbers=None) -> np.ndarray:
        assert padding == "SAME"
        sh, sw = strides
        kh, kw, _, _ = w.shape
        _, h, wd, _ = x.shape
        oh, ow = -(-h // sh), -(-wd // sw)
        ph = max((oh - 1) * sh + kh - h, 0)
        pw = max((ow - 1) * sw + kw - wd, 0)
        xp = np.pad(x, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(1, 2))[:, ::sh, ::sw]
        return np.einsum("nhwcij,ijco->nhwo", win, w, optimize=True).astype(np.float32)

    def _reduce_window_max(x: np.ndarray, init_val, reducer, win_dims, win_strides, padding: str) -> np.ndarray:
        n, h, wd, c = x.shape
        return x.reshape(n, h // 2, 2, wd // 2, 2, c).max(axis=(2, 4))

    def _log_softmax(x: np.ndarray) -> np.ndarray:
        m = x.max(axis=-1, keepdims=True)
        y = x - m
        return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = np
    jax_mod.jit = lambda fn: fn
    jax_mod.nn = types.SimpleNamespace(relu=lambda x: np.maximum(x, 0), log_softmax=_log_softmax)
    jax_mod.lax = types.SimpleNamespace(
        max=np.maximum,
        conv_general_dilated=_conv_nhwc_hwio,
        reduce_window=_reduce_window_max,
    )
    jax_mod.random = types.SimpleNamespace(
        split=lambda key: (int(key) + 1, int(key) + 2),
        bernoulli=lambda k, p, shape: (np.random.default_rng(int(k)).random(shape) < p).astype(np.float32),
    )

    monkeypatch.setitem(sys.modules, "jax", jax_mod)
    monkeypatch.setitem(sys.modules, "jax.numpy", np)
    monkeypatch.delitem(sys.modules, "net2", raising=False)

    net2 = _load_kit_module("letter-reader-kit/net2.py", "net2")
    params = net2.init2(seed=3, nc=5, W=(2, 3, 4, 5))
    x_f = np.ones((2, 64, 64), dtype=np.float32) * 0.5
    logits_drop = net2.fwd2(params, x_f, key=11, drop=0.25)
    assert logits_drop.shape == (2, 5) and np.isfinite(logits_drop).all()

    x_u8 = np.full((3, 64, 64), 128, dtype=np.uint8)
    logp = net2.predict2(params, x_u8, bs=2, avg=((0, 0), (1, -1)))
    assert logp.shape == (3, 5) and np.isfinite(logp).all()

    monkeypatch.delitem(sys.modules, "net2", raising=False)
