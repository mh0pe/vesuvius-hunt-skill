"""Offline synthetic statement-coverage tests for kit/ladder subkits:
bent-rows, closing-gaps, foam-check, raw-check, read-level, and roll-map.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib
import json
import multiprocessing
from pathlib import Path
import pickle
import runpy
import subprocess
import sys
import types

import cv2
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
LADDER = ROOT / "kit" / "ladder"
BENT_DIR = LADDER / "bent-rows"
CLOSE_DIR = LADDER / "closing-gaps"
FOAM_DIR = LADDER / "foam-check"
RAW_DIR = LADDER / "raw-check"
READ_DIR = LADDER / "read-level"
ROLL_DIR = LADDER / "roll-map"


class _InProcessPool:
    """Deterministic single-process stand-in for multiprocessing.Pool so coverage tracks workers."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def map(self, fn, iterable, chunksize=None):
        return [fn(x) for x in iterable]

    def imap_unordered(self, fn, iterable, chunksize=None):
        return [fn(x) for x in iterable]


def _load_module(directory: Path, name: str):
    path_str = str(directory)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    return importlib.import_module(name)


def _make_periodic_row_map(h_px=140, w_px=160, mm=0.15, step_mm=5.0, slope=0.05, bg=65, ink=235, seed=7):
    """Synthetic papyrus image (uint8) with 0 border, quiet ground, and periodic letter-like blobs."""
    rng = np.random.default_rng(seed)
    img = rng.integers(bg - 4, bg + 5, size=(h_px, w_px), dtype=np.uint8)
    img[:2, :] = 0
    img[-2:, :] = 0
    img[:, :2] = 0
    img[:, -2:] = 0
    xs_mm = np.arange(w_px) * mm
    for k in range(3):
        y_center_mm = 3.5 + k * step_mm + slope * (xs_mm - xs_mm.mean())
        for x_c in range(8, w_px - 8, 14):
            yc = int(round(y_center_mm[x_c] / mm))
            y0, y1 = max(3, yc - 3), min(h_px - 3, yc + 4)
            x0, x1 = max(3, x_c - 3), min(w_px - 3, x_c + 4)
            img[y0:y1, x0:x1] = ink
    return img


def _make_local_zarr(base_dir: Path, alias="demo", vol_name="demo.zarr", shape=(32, 32, 32), chunks=(16, 16, 16), fill_fn=None):
    """Create an offline unfiltered Zarr v2 volume + CT scope manifest outside the repo checkout."""
    base = base_dir.resolve()
    ct_root = base / "ct_root"
    level_dir = ct_root / vol_name / "0"
    level_dir.mkdir(parents=True, exist_ok=True)
    zarray = {
        "zarr_format": 2,
        "order": "C",
        "filters": None,
        "chunks": list(chunks),
        "shape": list(shape),
        "dtype": "|u1",
        "dimension_separator": ".",
        "compressor": None,
    }
    (level_dir / ".zarray").write_text(json.dumps(zarray), encoding="utf-8")
    nz = (shape[0] + chunks[0] - 1) // chunks[0]
    ny = (shape[1] + chunks[1] - 1) // chunks[1]
    nx = (shape[2] + chunks[2] - 1) // chunks[2]
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                if fill_fn is not None:
                    blk = fill_fn(iz, iy, ix, chunks)
                else:
                    blk = np.full(chunks, (40 + 25 * iz + 15 * iy + 7 * ix) % 255, dtype=np.uint8)
                (level_dir / f"{iz}.{iy}.{ix}").write_bytes(np.ascontiguousarray(blk, dtype=np.uint8).tobytes())
    manifest_path = base / f"manifest_{alias}.json"
    manifest = {
        alias: {
            "volume": vol_name,
            "level": 0,
            "um": 8.0,
            "chunks": {"0": "all-local"},
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return ct_root, manifest_path


# ---------------------------------------------------------------------------
# 1. kit/ladder/bent-rows/*
# ---------------------------------------------------------------------------


def test_bentrow_core_slow_fast_and_cli(tmp_path, monkeypatch):
    B = _load_module(BENT_DIR, "bentrow")
    F = _load_module(BENT_DIR, "fastrow")
    H = _load_module(BENT_DIR, "honest")
    F.patch(B)

    mm = 0.15
    a = _make_periodic_row_map(h_px=130, w_px=160, mm=mm, step_mm=5.0, slope=0.06)
    v, ok = B.coarse(a, mm)
    P, ok_s = B.strips(v, ok)
    assert P.shape[0] >= 8 and ok_s.any()

    steps = np.array([4.8, 5.0, 5.2])
    E = B.energy(P, 5.0)

    # Exercise both slow reference and fastrow-patched path & straight
    pull = np.full(len(P), 0.04)
    s_fast, o_fast = B.path(E, 5.0, pull=None)
    s_fast_p, _ = B.path(E, 5.0, pull=pull)
    s_slow, o_slow = B.path_slow(E, 5.0, pull=None)
    s_slow_p, _ = B.path_slow(E, 5.0, pull=pull)
    np.testing.assert_allclose(s_fast, s_slow, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(o_fast, o_slow, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_fast_p, s_slow_p, rtol=1e-5, atol=1e-5)

    st_fast, d_fast = B.straight(E, 5.0)
    st_slow, d_slow = B.straight_slow(E, 5.0)
    np.testing.assert_allclose(st_fast, st_slow, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_fast, d_slow, rtol=1e-5, atol=1e-5)

    # Also ensure fastrow._core takes both c-1 and c+1 slope transitions
    E_wave = np.zeros((6, 40), dtype=float)
    for idx, pos in enumerate((5, 7, 10, 14, 11, 8)):
        E_wave[idx, pos] = 10.0
    score_w, D_w, C_w = F._core(E_wave, np.zeros((6, len(B.SL))), np.arange(-9, 10, dtype=np.int64), 0.01)
    assert np.isfinite(score_w) and len(D_w) == 6 and len(C_w) == 6

    # fitpull & course error/interp branches
    assert len(B.fitpull(pull, len(P))) == len(P)
    stretched = B.fitpull(pull[:-1], len(P))
    assert len(stretched) == len(P)
    with pytest.raises(ValueError):
        B.fitpull([0.1], len(P))
    with pytest.raises(ValueError, match="nan"):
        B.course(P, pull=np.append(pull[:-1], np.nan), steps=steps)

    # analyse with shuffles + cut (turnwith True and False)
    res = B.analyse(a, mm, pull=pull, shuffles=2, seed=3, steps=steps)
    assert "shuffled_bent_as_good" in res and len(res["rows"]) >= 2
    r0 = res["rows"][0]
    c_up, x_up = B.cut(a, mm, res, r0, turnwith=True)
    c_flat, x_flat = B.cut(a, mm, res, r0, high=5.5, turnwith=False)
    assert c_up.ndim == 2 and c_flat.ndim == 2 and len(x_up) > 0 and len(x_flat) > 0

    # honest.patch on bentrow (early return) and on a legacy module without coarse_all
    H.patch(B)
    legacy = types.SimpleNamespace(
        coarse=lambda arr, m: (np.array([[0.05, 0.25]], dtype="f4"), np.ones((1, 2), dtype="f4"))
    )
    H.patch(legacy)
    hv, hok = legacy.coarse(a, mm)
    assert hv[0, 0] == 0.0 and hv[0, 1] == pytest.approx(0.25) and hok.shape == (1, 2)

    # Run bentrow.py __main__ with fastrow blocked so slow-path import fallback + CLI execute
    v3_p = tmp_path / "v3.png"
    v5_p = tmp_path / "v5.png"
    cv2.imwrite(str(v3_p), a)
    cv2.imwrite(str(v5_p), np.clip(a.astype(int) + 1, 0, 255).astype(np.uint8))
    slope_p = tmp_path / "slope.npy"
    np.save(slope_p, np.full((4, 6), 0.02, dtype=np.float32))
    out_dir = tmp_path / "bent_out"

    monkeypatch.setitem(sys.modules, "fastrow", None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(BENT_DIR / "bentrow.py"),
            str(mm),
            str(v3_p),
            str(v5_p),
            str(out_dir),
            "turn",
            f"slope={slope_p}",
            "shuffles=2",
            "x0=0",
            f"x1={a.shape[1] * mm:.2f}",
        ],
    )
    runpy.run_path(str(BENT_DIR / "bentrow.py"), run_name="__main__")
    assert (out_dir / "rows.json").is_file()
    assert (out_dir / "rows.png").is_file()


def test_bestcut_levelmap_and_twocut(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENT_DIR))
    BC = _load_module(BENT_DIR, "bestcut")
    LM = _load_module(BENT_DIR, "levelmap")
    TW = _load_module(BENT_DIR, "twocut")

    mm = 0.2
    steps = np.array([4.8, 5.0, 5.2])
    front = _make_periodic_row_map(h_px=95, w_px=120, mm=mm, step_mm=5.0, slope=0.04, seed=11)
    rng = np.random.default_rng(19)
    back = rng.integers(55, 70, size=front.shape, dtype=np.uint8)
    back[:2, :] = 0

    # bestcut: normal, left_out (saturated papyrus), and empty/faint
    r_bc = BC.run(front, mm, back=back, shuffles=2, seed=1, steps=steps)
    assert r_bc is not None and r_bc["cut"] in BC.CUTS
    saturated = np.full((60, 80), 245, dtype=np.uint8)
    r_sat = BC.run(saturated, mm, shuffles=2, cuts=("usual", ".50"), steps=steps)
    assert r_sat is not None and r_sat["cut"] is None and set(r_sat["left_out"]) == {"usual", ".50"}
    faint = np.full((60, 80), 20, dtype=np.uint8)
    assert BC.run(faint, mm, shuffles=2, cuts=(".50",), steps=steps) is None

    # levelmap: course, level, back-mapping lambda, and CLI
    X, d, s, c = LM.course(front, mm, steps=steps)
    q = LM.level(front, mm, others=[back], steps=steps)
    assert len(q["maps"]) == 2 and q["step"] in steps
    bx, by = q["back"](5, 5)
    assert np.isfinite(bx) and np.isfinite(by)

    # twocut: run with pull, faint None return, and CLI
    pull = np.zeros(int(round(front.shape[1] * mm / BC.B.C)) // 13)
    r_tw = TW.run(front, mm, back=back, shuffles=2, seed=2, steps=steps, pull=pull)
    assert r_tw is not None and np.isfinite(r_tw["z"])
    assert TW.run(faint, mm, shuffles=2, steps=steps) is None

    # CLI runs for bestcut (>82 mm wide to hit width note), levelmap, and twocut
    wide_front = _make_periodic_row_map(h_px=36, w_px=166, mm=0.5, step_mm=5.0, seed=23)
    wide_back = np.full_like(wide_front, 25)
    f3, f5 = tmp_path / "f3.png", tmp_path / "f5.png"
    b3, b5 = tmp_path / "b3.png", tmp_path / "b5.png"
    cv2.imwrite(str(f3), wide_front)
    cv2.imwrite(str(f5), np.clip(wide_front.astype(int) + 1, 0, 255).astype(np.uint8))
    cv2.imwrite(str(b3), wide_back)
    cv2.imwrite(str(b5), wide_back)

    monkeypatch.setattr(
        sys,
        "argv",
        [str(BENT_DIR / "bestcut.py"), "0.5", str(f3), str(f5), "shuffles=1", f"back={b3},{b5}"],
    )
    runpy.run_path(str(BENT_DIR / "bestcut.py"), run_name="__main__")

    small_front = _make_periodic_row_map(h_px=36, w_px=44, mm=0.5, step_mm=5.0, seed=29)
    small_back = np.full_like(small_front, 25)
    sf3, sf5 = tmp_path / "sf3.png", tmp_path / "sf5.png"
    sb3, sb5 = tmp_path / "sb3.png", tmp_path / "sb5.png"
    cv2.imwrite(str(sf3), small_front)
    cv2.imwrite(str(sf5), np.clip(small_front.astype(int) + 1, 0, 255).astype(np.uint8))
    cv2.imwrite(str(sb3), small_back)
    cv2.imwrite(str(sb5), small_back)

    lvl_out = tmp_path / "level.png"
    monkeypatch.setattr(sys, "argv", [str(BENT_DIR / "levelmap.py"), "0.5", str(sf3), str(sf5), str(lvl_out)])
    runpy.run_path(str(BENT_DIR / "levelmap.py"), run_name="__main__")
    assert lvl_out.is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        [str(BENT_DIR / "twocut.py"), "0.5", str(sf3), str(sf5), "shuffles=1", f"back={sb3},{sb5}"],
    )
    runpy.run_path(str(BENT_DIR / "twocut.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 2. kit/ladder/closing-gaps/*
# ---------------------------------------------------------------------------


def test_closegaps_sheet_and_piece_formats(tmp_path, monkeypatch):
    CG = _load_module(CLOSE_DIR, "closegaps")

    # No-gap sheet exercises n == 0 branch
    yy, xx = np.mgrid[0:30, 0:30].astype(np.float64)
    X_plane = np.stack([10.0 + xx * 4.0, 20.0 + yy * 4.0, 50.0 + 0.1 * xx + 0.05 * yy], axis=-1)
    ok_full = np.ones((30, 30), dtype=bool)
    _, f0, info0 = CG.close(X_plane, ok_full, 0.4)
    assert not f0.any() and info0["closed"] == 0
    ctrl0 = CG.control(X_plane, ok_full, 0.4)
    assert ctrl0["gaps"] == 0

    # Sheet format ('yx', 'z', 'dz', 'um') with one 3x3 hole (1.44 mm^2 >= 0.8) and one tiny 1x1 hole (< 0.8)
    ok = np.ones((32, 32), dtype=bool)
    ok[14:17, 14:17] = False
    ok[5, 5] = False
    yx = np.where(ok[..., None], np.round(X_plane[:32, :32] if False else np.dstack([20.0 + np.mgrid[0:32, 0:32][0] * 4.0, 10.0 + np.mgrid[0:32, 0:32][1] * 4.0]) * 8), 0).astype(np.uint16)
    z = np.full(32, 50.0, dtype=np.float32)
    dz = np.zeros((32, 32), dtype=np.int32)
    sheet_in = tmp_path / "sheet_pos.npz"
    sheet_out = tmp_path / "sheet_closed.npz"
    np.savez(sheet_in, yx=yx, z=z, dz=dz, um=np.float32(50.0))

    monkeypatch.setattr(sys, "argv", [str(CLOSE_DIR / "closegaps.py"), str(sheet_in), str(sheet_out)])
    runpy.run_path(str(CLOSE_DIR / "closegaps.py"), run_name="__main__")
    saved_sheet = np.load(sheet_out)
    assert saved_sheet["filled"].any() and saved_sheet["filled_map"].shape == (64, 64)

    # Piece format ('pos_xyz_every4', 'mask')
    gy, gx = np.mgrid[0:24, 0:24].astype(np.float32)
    pos4 = np.stack([15.0 + gx * 4.0, 25.0 + gy * 4.0, 40.0 + 0.05 * gx], axis=-1)
    pos4[10:13, 10:13] = -1.0
    mask = np.ones((98, 98), dtype=bool)
    mask[40:52, 40:52] = False
    piece_in = tmp_path / "piece.npz"
    piece_out = tmp_path / "piece_closed.npz"
    np.savez(piece_in, pos_xyz_every4=pos4, mask=mask, um=np.float32(25.0))

    monkeypatch.setattr(sys, "argv", [str(CLOSE_DIR / "closegaps.py"), str(piece_in), str(piece_out)])
    runpy.run_path(str(CLOSE_DIR / "closegaps.py"), run_name="__main__")
    saved_piece = np.load(piece_out)
    assert saved_piece["filled"].any() and saved_piece["filled_map"].shape == (98, 98)


# ---------------------------------------------------------------------------
# 3. kit/ladder/foam-check/*
# ---------------------------------------------------------------------------


def test_foam_check_grain_and_zr(tmp_path, monkeypatch):
    G = _load_module(FOAM_DIR, "grain")
    ZR = _load_module(FOAM_DIR, "zr")

    rng = np.random.default_rng(42)
    layers = rng.integers(30, 220, size=(3, 56, 56), dtype=np.uint8)
    g = G.field(layers)
    assert g.shape == (56, 56)

    mm_mask = np.ones((56, 56), dtype=bool)
    mark = np.ones((5, 5), dtype=bool)
    # Guard checks: too small mark, out-of-bounds, insufficient papyrus under mark, insufficient background samples
    assert G.place(g, mm_mask, np.ones((3, 3), dtype=bool), 10, 10, rng) is None
    assert G.place(g, mm_mask, mark, -1, 10, rng) is None
    sparse_mask = np.zeros((56, 56), dtype=bool)
    assert G.place(g, sparse_mask, mark, 10, 10, rng) is None
    island_mask = np.zeros((56, 56), dtype=bool)
    island_mask[20:26, 20:26] = True
    assert G.place(g, island_mask, mark, 20, 20, rng, n=70, win=20) is None

    placed = G.place(g, mm_mask, mark, 24, 24, rng, n=80, win=22)
    assert placed is not None and placed[3] == 80

    # zr.Z local Zarr box reads + validation errors
    ct_root, manifest = _make_local_zarr(tmp_path, alias="demo", vol_name="demo.zarr", shape=(32, 32, 32), chunks=(16, 16, 16))
    _, bad_manifest = _make_local_zarr(tmp_path, alias="rect", vol_name="rect.zarr", shape=(32, 32, 16), chunks=(16, 16, 8))

    monkeypatch.setenv("HUNT_CT_PUBLIC", "0")
    monkeypatch.setenv("HUNT_CT_ROOT", str(ct_root))
    monkeypatch.setenv("HUNT_CT_MANIFEST", str(bad_manifest))
    with pytest.raises(ValueError, match="cubic"):
        ZR.Z("rect")

    monkeypatch.setenv("HUNT_CT_MANIFEST", str(manifest))
    zvol = ZR.Z("demo")
    with ThreadPoolExecutor(2) as pool:
        box = zvol.box([8, 10, 12], [24, 26, 28], pool)
        assert box.shape == (16, 16, 16)
        with pytest.raises(ValueError, match="outside volume"):
            zvol.box([-1, 0, 0], [8, 8, 8], pool)
        with pytest.raises(ValueError, match="Mismatched"):
            zvol.box([0, 0, 0], [8, 8, 8], pool, out=np.empty((4, 4, 4), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 4. kit/ladder/raw-check/*
# ---------------------------------------------------------------------------


def test_rawcheck_end_to_end_via_runpy(tmp_path, monkeypatch):
    def _fill_ct(iz, iy, ix, chunks):
        blk = np.full(chunks, 125, dtype=np.uint8)
        # Add a low-density crack strip and a high-density lump near sheet Z=48 (iz=1, local z=0)
        blk[:, 8:36, 18:21] = 25
        blk[:, 12:20, 12:20] = 245
        return blk

    ct_root, manifest = _make_local_zarr(
        tmp_path, alias="rawdemo", vol_name="rawdemo.zarr", shape=(96, 96, 96), chunks=(48, 48, 48), fill_fn=_fill_ct
    )
    monkeypatch.setenv("HUNT_CT_PUBLIC", "0")
    monkeypatch.setenv("HUNT_CT_ROOT", str(ct_root))
    monkeypatch.setenv("HUNT_CT_MANIFEST", str(manifest))

    # Build 'yx' position file (40x40 -> 80x80 ink maps at st=2) lying at Z=48, Y=20..59, X=20..59
    gy, gx = np.mgrid[0:40, 0:40].astype(np.float32)
    yx = np.dstack([(20.0 + gy) * 8.0, (20.0 + gx) * 8.0]).astype(np.uint16)
    z = np.full(40, 48.0, dtype=np.float32)
    dz = np.zeros((40, 40), dtype=np.int32)
    pos_yx = tmp_path / "pos_yx.npz"
    np.savez(pos_yx, yx=yx, z=z, dz=dz)

    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    rng = np.random.default_rng(5)
    for face in ("rev", "fwd"):
        for d in ("-4", "+0", "+4"):
            im = rng.integers(75, 95, size=(80, 80), dtype=np.uint8)
            if face == "rev":
                im[14:26, 14:26] = 230  # >= 60 strong ink pixels for letter A
                im[45:47, 45:47] = 230  # < 60 strong ink pixels for letter B
            cv2.imwrite(str(maps_dir / f"map_{face}_{d}.png"), im)

    out1 = tmp_path / "raw_out1"
    job1 = tmp_path / "job1.json"
    job1.write_text(
        json.dumps(
            {
                "scan": "rawdemo",
                "out": str(out1),
                "pos": str(pos_yx),
                "maps": [str(maps_dir / "map_{q}_{d}.png")],
                "depths": ["-4", "+0", "+4"],
                "letters": [["A", 12, 12, 28, 28], ["B", 44, 44, 50, 50]],
                "pictures": 1,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", [str(RAW_DIR / "rawcheck.py"), str(job1)])
    ns = runpy.run_path(str(RAW_DIR / "rawcheck.py"), run_name="__main__")
    assert (out1 / "raw.npz").is_file()
    assert (out1 / "letter-01.png").is_file()
    assert (out1 / "numbers.json").is_file()

    # Check Scan.at out-of-bounds guard and duplicate output folder guard
    with pytest.raises(ValueError, match="outside the volume"):
        ns["sc"].at(np.array([[-1, 0, 0]], dtype=np.int32))
    with pytest.raises(FileExistsError):
        runpy.run_path(str(RAW_DIR / "rawcheck.py"), run_name="__main__")

    # Second run covering pos_xyz_every4 branch (st=4: 20x20 -> 80x80) with pictures=0
    gy4, gx4 = np.mgrid[0:20, 0:20].astype(np.float32)
    pos4 = np.stack([24.0 + gx4, 24.0 + gy4, np.full_like(gx4, 48.0)], axis=-1)
    mask4 = np.ones((80, 80), dtype=np.uint8)
    pos_p4 = tmp_path / "pos_every4.npz"
    np.savez(pos_p4, pos_xyz_every4=pos4, mask=mask4)
    out2 = tmp_path / "raw_out2"
    job2 = tmp_path / "job2.json"
    job2.write_text(
        json.dumps(
            {
                "scan": "rawdemo",
                "out": str(out2),
                "pos": str(pos_p4),
                "maps": [str(maps_dir / "map_{q}_{d}.png")],
                "depths": ["-4", "+0", "+4"],
                "letters": [],
                "pictures": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [str(RAW_DIR / "rawcheck.py"), str(job2)])
    runpy.run_path(str(RAW_DIR / "rawcheck.py"), run_name="__main__")
    assert (out2 / "numbers.json").is_file()


# ---------------------------------------------------------------------------
# 5. kit/ladder/read-level/*
# ---------------------------------------------------------------------------


def _write_20_sheet_maps(maps_dir: Path, prefix="S1__j01", h_px=120, w_px=160, mm=0.15):
    """Write 20 distinct grayscale PNGs (v3g & v5g x rev & fwd x 5 depths) passing check_job.png_size."""
    maps_dir.mkdir(parents=True, exist_ok=True)
    base_rev = _make_periodic_row_map(h_px=h_px, w_px=w_px, mm=mm, step_mm=5.0, slope=0.02, seed=31)
    rng = np.random.default_rng(77)
    idx = 0
    for reader in ("v3g", "v5g"):
        for face in ("rev", "fwd"):
            for depth in ("-8", "-4", "+0", "+4", "+8"):
                idx += 1
                if face == "rev":
                    arr = np.clip(base_rev.astype(int) + (idx % 5) - 2, 0, 255).astype(np.uint8)
                else:
                    arr = rng.integers(55, 80, size=(h_px, w_px), dtype=np.uint8)
                    arr[10:25, 10:25] = 170 if depth == "+8" else 70
                arr[:2, :] = 0
                arr[-2:, :] = 0
                arr[:, :2] = 0
                arr[:, -2:] = 0
                arr[5, 5 + idx] = np.uint8(90 + idx)  # guarantees unique IDAT SHA-256 across all 20 maps
                cv2.imwrite(str(maps_dir / f"{prefix}__{reader}__{face}__{depth}.png"), arr)


class _FakeReader:
    def __init__(self, model_path, threads=0):
        self.model_path = model_path

    def __call__(self, X):
        out = np.full((len(X), 25), 0.008, dtype=np.float32)
        for i in range(len(X)):
            out[i, (i * 3) % 24] = 0.62
            out[i, (i * 3 + 1) % 24] = 0.22  # second letter > 0.3 * max exercises '/' branch in name()
        out[:, 24] = 0.02
        return out


def test_depthbal_partseg_and_segsany_via_runpy(tmp_path, monkeypatch):
    maps_dir = tmp_path / "maps"
    _write_20_sheet_maps(maps_dir, prefix="SC__j01", h_px=80, w_px=100, mm=0.2)
    # Add a partial second sheet j02 (only +0 rev v3g) so depthbal exercises auto-discovery + missing-depth nan
    cv2.imwrite(str(maps_dir / "SC__j02__v3g__rev__+0.png"), np.full((80, 100), 50, dtype=np.uint8))

    monkeypatch.setattr(multiprocessing, "Pool", _InProcessPool)
    monkeypatch.setattr(sys, "argv", [str(READ_DIR / "depthbal.py"), str(maps_dir), "SC", "0.2"])
    runpy.run_path(str(READ_DIR / "depthbal.py"), run_name="__main__")

    # partseg.py: pre-create one .read.pkl so both cached and uncached branches run
    part_dir = maps_dir / "part"
    part_dir.mkdir(exist_ok=True)
    (part_dir / "segA_depth0.read.pkl").write_bytes(b"cached")

    def _fake_partseg_run(cmd, **kwargs):
        if "word" in cmd:
            out_txt = "Greek row, mirror, back 1.40 0.30 0.20 | lead 1.10\nh1\nh2\nh3\n  words (2): ΑΒΓΔ 0.85\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out_txt, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_partseg_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(READ_DIR / "partseg.py"),
            str(maps_dir) + "/",
            "SC",
            "0.2",
            "j01",
            "segA",
            "2,4,14,4",
            "3,6,9,12",
            "1",
            "ΑΒΓΔ",
        ],
    )
    runpy.run_path(str(READ_DIR / "partseg.py"), run_name="__main__")

    # segsany.py: test cached (.read.pkl exists), returncode==0, and returncode!=0
    segs_out = tmp_path / "segs_out"
    segs_out.mkdir()
    (segs_out / "cached_seg.read.pkl").write_bytes(b"done")
    segs_json = tmp_path / "segs.json"
    segs_json.write_text(
        json.dumps(
            {
                "dir": str(maps_dir) + "/",
                "scroll": "SC",
                "mm": 0.2,
                "depths": ["+0", "+4", "-4"],
                "out": str(segs_out) + "/",
                "segs": {
                    "cached_seg": ["j01", 1, 2, 12, 2],
                    "ok_seg": ["j01", 1, 3, 12, 3],
                    "err_seg": ["j01", 1, 4, 12, 4],
                },
            }
        ),
        encoding="utf-8",
    )

    def _fake_segs_run(cmd, **kwargs):
        if "read" in cmd and any("err_seg" in str(c) for c in cmd):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="synthetic read failure")
        return subprocess.CompletedProcess(cmd, 0, stdout="first\nline 0 summary", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_segs_run)
    monkeypatch.setattr(sys, "argv", [str(READ_DIR / "segsany.py"), str(segs_json), "1"])
    runpy.run_path(str(READ_DIR / "segsany.py"), run_name="__main__")


def test_readlevel_module_and_cli(tmp_path, monkeypatch):
    # Create synthetic language dictionary (words.pkl) in tmp_path
    lang_dir = tmp_path / "lang"
    lang_dir.mkdir()
    words_data = {
        "herc": {"ΑΒΓΔ": 6, "ΕΖΗΘ": 4, "ΙΚΛΜΝ": 3},
        "per": {},
        "perseus": {"ΑΒΓΔ": 12, "ΟΠΡΣ": 9, "ΤΥΦΧΨΩ": 5, "ΚΑΛΟΣ": 7},
    }
    with (lang_dir / "words.pkl").open("wb") as f:
        pickle.dump(words_data, f)
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(lang_dir))

    RL = _load_module(READ_DIR, "readlevel")
    monkeypatch.setattr(RL, "W_", None)
    monkeypatch.setattr(RL, "Pool", _InProcessPool)
    monkeypatch.setattr(RL, "Reader", _FakeReader)
    monkeypatch.setattr(RL, "checked", lambda path, sha: path)
    monkeypatch.setattr(RL.TW, "STEPS", np.array([4.8, 5.0, 5.2]))

    maps_dir = tmp_path / "rl_maps"
    mm = 0.15
    _write_20_sheet_maps(maps_dir, prefix="S1__j01", h_px=120, w_px=160, mm=mm)
    rev_glob = str(maps_dir / "S1__j01__*__rev__*.png")
    fwd_glob = str(maps_dir / "S1__j01__*__fwd__*.png")

    other_dir = tmp_path / "rl_other"
    _write_20_sheet_maps(other_dir, prefix="S1__j99", h_px=120, w_px=160, mm=mm)
    other_fwd_glob = str(other_dir / "S1__j99__*__fwd__*.png")

    # Validation guards in mean, input_groups, and lay
    bad_png = tmp_path / "rgb.png"
    cv2.imwrite(str(bad_png), np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Unreadable or non-grayscale"):
        RL.mean([str(bad_png)])
    with pytest.raises(ValueError, match="scoped glob"):
        RL.input_groups(str(bad_png), fwd_glob)
    with pytest.raises(ValueError, match="five signed depths"):
        RL.input_groups(str(maps_dir / "S1__j01__*__rev__+0.png"), fwd_glob)
    with pytest.raises(ValueError, match="one sheet"):
        RL.input_groups(rev_glob, other_fwd_glob)

    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    cv2.imwrite(str(dup_dir / "S1__j01__v3a__rev__+0.png"), np.full((12, 12), 40, dtype=np.uint8))
    cv2.imwrite(str(dup_dir / "S1__j01__v3b__rev__+0.png"), np.full((12, 12), 41, dtype=np.uint8))
    with pytest.raises(ValueError, match="Duplicate"):
        RL.input_groups(str(dup_dir / "*.png"), fwd_glob)

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    cv2.imwrite(str(mismatch_dir / "S1__j01__v3g__rev__+0.png"), np.full((12, 12), 40, dtype=np.uint8))
    cv2.imwrite(str(mismatch_dir / "S1__j01__v3g__rev__+4.png"), np.full((14, 12), 41, dtype=np.uint8))
    with pytest.raises(ValueError, match="single grid"):
        RL.input_groups(str(mismatch_dir / "*.png"), fwd_glob)

    with pytest.raises(ValueError, match="positive scale"):
        RL.lay(types.SimpleNamespace(mm=-1.0, window=0, out=str(tmp_path / "x"), rev=rev_glob, fwd=fwd_glob, line=None, bend=None))

    # 1) lay (full sheet rows mode) + duplicate prefix error
    out_rows = str(tmp_path / "out_rows")
    RL.lay(types.SimpleNamespace(mm=mm, window=0, out=out_rows, rev=rev_glob, fwd=fwd_glob, line=None, bend=None))
    assert Path(out_rows + ".npz").is_file() and Path(out_rows + ".png").is_file()
    with pytest.raises(ValueError, match="fresh layout"):
        RL.lay(types.SimpleNamespace(mm=mm, window=0, out=out_rows, rev=rev_glob, fwd=fwd_glob, line=None, bend=None))

    # 2) lay with --bend synthetic bend.npz
    bend_npz = tmp_path / "bend.npz"
    gh, gw = np.mgrid[0:5, 0:6].astype(np.float32) * 4.8
    np.savez(
        bend_npz,
        mm_per_cell=np.float32(4.8),
        down=gh,
        along=gw,
        slope=np.zeros((5, 6), dtype=np.float32),
        lean=np.zeros((5, 6), dtype=np.float32),
        stretch_along=np.ones((5, 6), dtype=np.float32),
        stretch_down=np.ones((5, 6), dtype=np.float32),
        clear=np.ones((5, 6), dtype=np.float32),
    )
    out_bend = str(tmp_path / "out_bend")
    RL.lay(types.SimpleNamespace(mm=mm, window=0, out=out_bend, rev=rev_glob, fwd=fwd_glob, line=None, bend=str(bend_npz)))
    assert Path(out_bend + ".npz").is_file()

    # 3) lay with --line, then read, then word (plus error branches)
    out_line = str(tmp_path / "out_line")
    RL.lay(types.SimpleNamespace(mm=mm, window=0, out=out_line, rev=rev_glob, fwd=fwd_glob, line="2,4,22,4", bend=None))
    RL.read(out_line, 1)
    assert Path(out_line + ".read.pkl").is_file()
    with pytest.raises(ValueError, match="fresh output prefix"):
        RL.read(out_line, 1)

    bad_npz = str(tmp_path / "bad_checked")
    np.savez(bad_npz + ".npz", checked_maps=4)
    with pytest.raises(ValueError, match="full map checks"):
        RL.read(bad_npz, 1)

    # word() valid + validation guards
    RL.word(out_line, 0, "4.0,7.0,10.0,13.0", ["ΑΒΓΔ", "ΑΒΓϹ"])
    with pytest.raises(ValueError, match="aligned row"):
        RL.word(out_line, 99, "4.0,7.0,10.0,13.0", [])
    with pytest.raises(ValueError, match="3 to 16"):
        RL.word(out_line, 0, "4.0,3.0,5.0", [])
    with pytest.raises(ValueError, match="cover these sign"):
        RL.word(out_line, 0, "4.0,7.0,99.0", [])
    with pytest.raises(ValueError, match="Greek capital"):
        RL.word(out_line, 0, "4.0,7.0,10.0,13.0", ["ABCD"])

    # at_places and own edge cases
    with open(out_line + ".read.pkl", "rb") as fh:
        D = pickle.load(fh)
    Fs = D["row"][0]["F"]
    empty_q, empty_t = RL.own(Fs, 999.0, 1000.0)
    assert empty_q.shape == (0, 24) and empty_t.shape == (0,)
    with pytest.raises(ValueError, match="outside the row"):
        RL.at_places(Fs, [500.0])
    Fs_uncov = {s: dict(F, cov=np.zeros_like(F["cov"])) for s, F in Fs.items()}
    with pytest.raises(ValueError, match="Unsupported sign"):
        RL.at_places(Fs_uncov, [5.0])

    # incomplete scales & non-finite scores in word()
    bad_scales_prefix = str(tmp_path / "bad_scales")
    D_bad = {f: {0: dict(D[f][0], F={0.9: D[f][0]["F"][0.9]})} for f in RL.S3}
    with open(bad_scales_prefix + ".read.pkl", "wb") as fh:
        pickle.dump(D_bad, fh)
    with pytest.raises(ValueError, match="Incomplete row scales"):
        RL.word(bad_scales_prefix, 0, "4.0,7.0,10.0", [])

    nan_prefix = str(tmp_path / "nan_scores")
    D_nan = pickle.loads(pickle.dumps(D))
    for s in RL.SIZES:
        D_nan["row"][0]["F"][s]["P"][:] = np.nan
    with open(nan_prefix + ".read.pkl", "wb") as fh:
        pickle.dump(D_nan, fh)
    with pytest.raises(ValueError, match="Non-finite"):
        RL.word(nan_prefix, 0, "4.0,7.0,10.0", [])

    # CLI __main__ entrypoints via runpy: help, lay, read, word
    import lad as lad_mod
    import setup_models as sm_mod

    monkeypatch.setattr(multiprocessing, "Pool", _InProcessPool)
    monkeypatch.setattr(lad_mod, "Reader", _FakeReader)
    monkeypatch.setattr(sm_mod, "checked", lambda path, sha: path)

    monkeypatch.setattr(sys, "argv", [str(READ_DIR / "readlevel.py")])
    runpy.run_path(str(READ_DIR / "readlevel.py"), run_name="__main__")

    cli_out = str(tmp_path / "cli_rl")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(READ_DIR / "readlevel.py"),
            "lay",
            cli_out,
            "--rev",
            rev_glob,
            "--fwd",
            fwd_glob,
            "--mm",
            str(mm),
            "--line",
            "2,5,22,5",
        ],
    )
    runpy.run_path(str(READ_DIR / "readlevel.py"), run_name="__main__")

    monkeypatch.setattr(sys, "argv", [str(READ_DIR / "readlevel.py"), "read", cli_out, "1"])
    runpy.run_path(str(READ_DIR / "readlevel.py"), run_name="__main__")

    monkeypatch.setattr(sys, "argv", [str(READ_DIR / "readlevel.py"), "word", cli_out, "0", "4.0,7.0,10.0", "ΑΒΓ"])
    runpy.run_path(str(READ_DIR / "readlevel.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 6. kit/ladder/roll-map/*
# ---------------------------------------------------------------------------


def _build_roll_fixture(base_dir: Path, scroll="R0"):
    """Build synthetic posdir + mapdir with 3 valid overlapping sheets + 1 unmapped/inverted sheet."""
    posdir = base_dir / "pos"
    mapdir = base_dir / "maps"
    posdir.mkdir()
    mapdir.mkdir()

    um = 50.0  # pos grid step = 8 * 50 / 1000 = 0.4 mm; map pixel = 0.2 mm
    h_pos, w_pos = 85, 320  # 34 mm high x 128 mm wide; map is 170 x 640
    z_vox = np.linspace(100.0, 780.0, h_pos, dtype=np.float32)  # 5..39 mm

    specs = [
        ("j1", 9.6, 6.4, 0.0),   # ~160 mm span
        ("j2", 9.4, 6.2, 0.2),   # overlaps j1 over ~150 mm with 0.01+ mm scan offset
        ("j3", 6.6, 3.8, 0.0),   # extends roll inward so total S span > 260 mm
    ]
    gy, gx = np.mgrid[0:h_pos, 0:w_pos].astype(np.float32)
    for j, t_hi, t_lo, shift_mm in specs:
        turn = np.linspace(t_hi, t_lo, w_pos, dtype=np.float32)
        shift_vox8 = shift_mm * 1000.0 / um * 8.0
        yx = np.dstack([(30.0 + gy * 8.0) * 8.0, (40.0 + gx * 8.0) * 8.0 + shift_vox8]).clip(1, 65000).astype(np.uint16)
        dz = np.zeros((h_pos, w_pos), dtype=np.int32)
        np.savez(posdir / f"{scroll}_{j}_pos.npz", um=np.float32(um), turn=turn, z=z_vox, yx=yx, dz=dz)

        # Map (2x pos grid = 170 x 640) with column gaps every ~60 mm (300 px) and horizontal lines every 5 mm (25 px)
        mh, mw = h_pos * 2, w_pos * 2
        S_approx = (np.linspace(t_hi, t_lo, mw) - 6.5) * 50.0
        yy = np.arange(mh)[:, None] * 0.2
        line_wave = (np.cos(2.0 * np.pi * yy / 5.0) > 0.35).astype(np.uint8)
        col_gap = ((np.mod(S_approx + 300.0, 60.0) < 8.0))[None, :]
        front = np.full((mh, mw), 95, dtype=np.uint8)
        front = np.where(line_wave & (~col_gap), 215, front).astype(np.uint8)
        front = np.where(col_gap, 70, front).astype(np.uint8)
        back = np.full((mh, mw), 90, dtype=np.uint8)

        for reader in ("v3g", "v5r1g"):
            for d in ("+0", "+4") if j == "j1" else ("+0",):
                cv2.imwrite(str(mapdir / f"{scroll}__{j}__{reader}__rev__{d}.png"), front)
                cv2.imwrite(str(mapdir / f"{scroll}__{j}__{reader}__fwd__{d}.png"), back)

    return scroll, posdir, mapdir


def test_roll_cli_and_overlap_gapdist_sheetsin_columns_kinds(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROLL_DIR))
    monkeypatch.setattr(multiprocessing, "Pool", _InProcessPool)
    scroll, posdir, mapdir = _build_roll_fixture(tmp_path)

    # 1) roll.py CLI: help, places (with ROLL_SCALE), picture, join, gaps
    monkeypatch.setattr(sys, "argv", [str(ROLL_DIR / "roll.py")])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROLL_DIR / "roll.py"), run_name="__main__")

    monkeypatch.setenv("ROLL_SCALE", str(posdir))
    monkeypatch.setattr(sys, "argv", [str(ROLL_DIR / "roll.py"), "places", scroll, str(posdir)])
    runpy.run_path(str(ROLL_DIR / "roll.py"), run_name="__main__")
    monkeypatch.delenv("ROLL_SCALE")

    pic_png = tmp_path / "roll_pic.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(ROLL_DIR / "roll.py"), "picture", scroll, str(posdir), str(mapdir), "-60", "140", "5", "38", str(pic_png), "4"],
    )
    runpy.run_path(str(ROLL_DIR / "roll.py"), run_name="__main__")
    assert pic_png.is_file()

    join_dir = tmp_path / "joined"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(ROLL_DIR / "roll.py"), "join", scroll, str(posdir), str(mapdir), "-40", "120", "5", "38", str(join_dir), "all"],
    )
    runpy.run_path(str(ROLL_DIR / "roll.py"), run_name="__main__")
    assert (join_dir / "who.npz").is_file() and (join_dir / "place.json").is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        [str(ROLL_DIR / "roll.py"), "gaps", scroll, str(posdir), str(mapdir), "j1", f"{posdir}:{mapdir}:j2"],
    )
    runpy.run_path(str(ROLL_DIR / "roll.py"), run_name="__main__")

    # 2) columns.py CLI: help, lay, gaps (with EXPECT & small N), lines, picture (also fallback font branch)
    COL = _load_module(ROLL_DIR, "columns")
    monkeypatch.setattr(COL, "Pool", _InProcessPool)

    monkeypatch.setattr(sys, "argv", [str(ROLL_DIR / "columns.py")])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROLL_DIR / "columns.py"), run_name="__main__")

    col_out = str(tmp_path / "col_roll")
    monkeypatch.setattr(
        sys, "argv", [str(ROLL_DIR / "columns.py"), "lay", scroll, str(posdir), str(mapdir), col_out]
    )
    runpy.run_path(str(ROLL_DIR / "columns.py"), run_name="__main__")
    assert Path(col_out + ".npz").is_file()

    monkeypatch.setenv("N", "12")
    monkeypatch.setenv("EXPECT", "54,66")
    COL.gaps(col_out, np_=1, N=12)
    assert Path(col_out + "-gaps.json").is_file()

    monkeypatch.setattr(sys, "argv", [str(ROLL_DIR / "columns.py"), "lines", col_out, "1"])
    runpy.run_path(str(ROLL_DIR / "columns.py"), run_name="__main__")
    assert Path(col_out + "-columns.csv").is_file()

    col_png = tmp_path / "columns_pic.png"
    monkeypatch.setattr(
        sys, "argv", [str(ROLL_DIR / "columns.py"), "picture", col_out, "Synthetic Roll", str(col_png)]
    )
    runpy.run_path(str(ROLL_DIR / "columns.py"), run_name="__main__")
    assert col_png.is_file()

    # Also cover Roll.files/maps empty return + OSError font fallback + zero-energy comb() guard
    from roll import Roll
    from PIL import ImageFont

    assert Roll(scroll, str(posdir), str(mapdir)).maps("j_missing") == (None, 0)
    assert COL.comb(np.zeros((20, 4)), np.arange(20, dtype=float), [5.0])[0] == -9.0
    orig_truetype = ImageFont.truetype

    def _selective_truetype(*a, **kw):
        if a and a[0] == "DejaVuSans.ttf":
            raise OSError("no DejaVuSans.ttf")
        return orig_truetype(*a, **kw)

    monkeypatch.setattr(ImageFont, "truetype", _selective_truetype)
    COL.picture(col_out, "Fallback Font", str(tmp_path / "columns_fallback.png"))

    def _run_main_and_flush(script_path: Path) -> None:
        ns = runpy.run_path(str(script_path), run_name="__main__")
        for val in list(ns.values()):
            g_dict = getattr(val, "__globals__", None)
            if isinstance(g_dict, dict) and g_dict.get("__name__") == "__main__":
                g_dict.clear()
        ns.clear()

    # 3) kinds.py via runpy (plus zero-norm rank guard)
    KIN = _load_module(ROLL_DIR, "kinds")
    assert KIN.rank(np.zeros((10, 2)), np.arange(2, dtype=float), 0.0, (0, 5.0, 0.0, 0.0), np.arange(10, dtype=float)) == (0.0, 59)
    monkeypatch.setattr(sys, "argv", [str(ROLL_DIR / "kinds.py"), col_out, col_out + "-columns.csv", "1"])
    _run_main_and_flush(ROLL_DIR / "kinds.py")
    assert Path(col_out + "-kinds.csv").is_file()

    # 4) sheetsin.py via runpy
    sheets_csv = tmp_path / "sheetsin.csv"
    monkeypatch.setattr(
        sys, "argv", [str(ROLL_DIR / "sheetsin.py"), scroll, str(posdir), col_out + "-columns.csv", str(sheets_csv)]
    )
    _run_main_and_flush(ROLL_DIR / "sheetsin.py")
    with sheets_csv.open(encoding="utf-8") as fh:
        rows_si = list(csv.DictReader(fh))
    assert len(rows_si) >= 1

    # 5) overlap.py via runpy (add an unmapped/inverted j4 so ras exception/None & non-overlap branches run too)
    np.savez(
        posdir / f"{scroll}_j4_pos.npz",
        um=np.float32(50.0),
        turn=np.array([4.0, 8.0], dtype=np.float32),  # inverted -> S1 < S0 -> exception in joined() caught by ras()
        z=np.array([100.0, 200.0], dtype=np.float32),
        yx=np.ones((2, 2, 2), dtype=np.uint16),
    )
    ov_csv = tmp_path / "overlap.csv"
    monkeypatch.setattr(
        sys, "argv", [str(ROLL_DIR / "overlap.py"), scroll, str(posdir), str(mapdir), str(ov_csv)]
    )
    _run_main_and_flush(ROLL_DIR / "overlap.py")
    assert ov_csv.is_file()

    # 6) gapdist.py via runpy (include ascending-turn / descending-z sheet j5 + sparse sheet j6 to cover all searchsorted branches)
    j1_pos = np.load(posdir / f"{scroll}_j1_pos.npz")
    np.savez(
        posdir / f"{scroll}_j5_pos.npz",
        um=j1_pos["um"],
        turn=j1_pos["turn"][::-1].copy(),
        z=j1_pos["z"][::-1].copy(),
        yx=j1_pos["yx"][::-1, ::-1].copy(),
    )
    yx_sparse = np.zeros_like(j1_pos["yx"])
    yx_sparse[:2, :2] = j1_pos["yx"][:2, :2]
    np.savez(
        posdir / f"{scroll}_j6_pos.npz",
        um=j1_pos["um"],
        turn=j1_pos["turn"],
        z=j1_pos["z"],
        yx=yx_sparse,
    )
    ov_extra = tmp_path / "overlap_extra.csv"
    with ov_csv.open(encoding="utf-8") as fh:
        ov_rows = list(csv.DictReader(fh))
    assert len(ov_rows) >= 1
    row_j5 = dict(ov_rows[0], sheet_a="j1", sheet_b="j5")
    row_j6 = dict(ov_rows[0], sheet_a="j1", sheet_b="j6")
    with ov_extra.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, list(ov_rows[0].keys()))
        writer.writeheader()
        writer.writerows([*ov_rows, row_j5, row_j6])

    gd_csv = tmp_path / "gapdist.csv"
    monkeypatch.setattr(sys, "argv", [str(ROLL_DIR / "gapdist.py"), str(posdir), str(ov_extra), str(gd_csv)])
    _run_main_and_flush(ROLL_DIR / "gapdist.py")
    assert gd_csv.is_file()
