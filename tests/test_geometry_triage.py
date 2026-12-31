"""Synthetic unit tests for scripts/geometry_triage.py (external delegation + NumPy fallback + CLI)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import geometry_triage as gt


def _block_external_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod_name in (
        "vesuvius_core",
        "vesuvius_core.fields",
        "vesuvius_core.fields.unwrap",
        "vesuvius_core.fields.coherence",
        "turn_placement",
        "turn_placement.ordered_turns",
        "geometry_qa",
        "geometry_qa.non_crossing",
        "geometry_qa.winding_integrality",
        "geometry_qa.uv_injectivity",
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)


def test_unwrap_fallback_smooth_dipole_and_vortex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _block_external_packages(monkeypatch)

    # 1. Smooth multi-turn ramp (.npy)
    yy, xx = np.mgrid[0:12, 0:12].astype(np.float64)
    true_phi = 0.75 * yy + 0.65 * xx
    wrapped = np.arctan2(np.sin(true_phi), np.cos(true_phi))
    npy_path = tmp_path / "smooth_phase.npy"
    np.save(npy_path, wrapped)
    out_smooth = tmp_path / "out" / "unwrap_smooth.json"

    assert gt.main(["--mode", "unwrap", "--input", str(npy_path), "--json-out", str(out_smooth)]) == 0
    rep = json.loads(out_smooth.read_text(encoding="utf-8"))
    assert rep["mode"] == "unwrap"
    assert rep["backend"] == "numpy-fallback"
    assert rep["positive_residues"] == 0 and rep["negative_residues"] == 0
    assert rep["reachable_fraction"] == 1.0
    assert rep["winding_span"] >= 2

    # 2. Dipole + unbalanced vortex with cost array (.npz)
    vortex_a = np.arctan2(yy - 3.5, xx - 3.5)
    vortex_b = -np.arctan2(yy - 3.5, xx - 8.5)
    vortex_c = np.arctan2(yy - 8.5, xx - 5.5)
    combo = np.arctan2(np.sin(vortex_a + vortex_b + vortex_c), np.cos(vortex_a + vortex_b + vortex_c))
    cost = np.ones((11, 11), dtype=np.float64) * 2.0
    npz_path = tmp_path / "vortex.npz"
    np.savez(npz_path, phase=combo, cost=cost)
    out_vortex = tmp_path / "unwrap_vortex.json"

    rep_v = gt.run_triage("unwrap", npz_path, out_vortex)
    assert rep_v["backend"] == "numpy-fallback"
    assert rep_v["positive_residues"] >= 1
    assert rep_v["negative_residues"] >= 1
    assert rep_v["net_charge"] == rep_v["positive_residues"] - rep_v["negative_residues"]
    assert 0.0 < rep_v["reachable_fraction"] <= 1.0


def test_unwrap_external_delegation_and_all_nan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, int] = {"res": 0, "unw": 0, "win": 0}
    fake_unwrap = types.ModuleType("vesuvius_core.fields.unwrap")

    def fake_residue_charges(phase: np.ndarray) -> np.ndarray:
        calls["res"] += 1
        out = np.zeros((phase.shape[0] - 1, phase.shape[1] - 1), dtype=np.int64)
        out[0, 0] = 1
        out[1, 1] = -1
        return out

    def fake_unwrap_branch_cut(phase: np.ndarray, cost: np.ndarray | None = None) -> np.ndarray:
        calls["unw"] += 1
        return phase + 4.0 * np.pi

    def fake_winding_index(phi: np.ndarray) -> np.ndarray:
        calls["win"] += 1
        return np.round(phi / (2.0 * np.pi)).astype(np.int64)

    fake_unwrap.residue_charges = fake_residue_charges  # type: ignore[attr-defined]
    fake_unwrap.unwrap_branch_cut = fake_unwrap_branch_cut  # type: ignore[attr-defined]
    fake_unwrap.winding_index = fake_winding_index  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vesuvius_core.fields.unwrap", fake_unwrap)

    json_in = tmp_path / "phase.json"
    json_in.write_text(json.dumps({"phase": [[0.0, 0.5, 1.0], [0.2, 0.7, 1.2], [0.4, 0.9, 1.4]]}), encoding="utf-8")
    out_json = tmp_path / "unwrap_ext.json"
    rep = gt.run_triage("unwrap", json_in, out_json)
    assert rep["backend"] == "vesuvius_core.fields"
    assert rep["positive_residues"] == 1 and rep["negative_residues"] == 1 and rep["net_charge"] == 0
    assert rep["winding_min"] == 2
    assert calls == {"res": 1, "unw": 1, "win": 1}

    # Verify --fallback bypasses installed external module, and all-NaN phi branch works
    rep_fb = gt.run_triage("unwrap", json_in, tmp_path / "unwrap_fb.json", force_fallback=True)
    assert rep_fb["backend"] == "numpy-fallback"

    fake_pkg = types.ModuleType("vesuvius_core.fields")
    fake_pkg.residue_charges = lambda p: np.zeros((p.shape[0] - 1, p.shape[1] - 1), dtype=int)  # type: ignore[attr-defined]
    fake_pkg.unwrap_branch_cut = lambda p, cost=None: np.full_like(p, np.nan, dtype=float)  # type: ignore[attr-defined]
    monkeypatch.delitem(sys.modules, "vesuvius_core.fields.unwrap")
    monkeypatch.setitem(sys.modules, "vesuvius_core.fields", fake_pkg)
    rep_nan = gt.run_triage("unwrap", json_in, tmp_path / "unwrap_nan.json")
    assert rep_nan["backend"] == "vesuvius_core.fields"
    assert rep_nan["reachable_fraction"] == 0.0
    assert rep_nan["winding_min"] is None and rep_nan["winding_max"] is None and rep_nan["winding_span"] == 0


def test_coherence_fallback_and_delegation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _block_external_packages(monkeypatch)

    r_ax = np.linspace(0.0, 4.0 * np.pi, 20)[:, None]
    coherent_polar = np.repeat(np.sin(r_ax), 24, axis=1)
    npz_in = tmp_path / "polar.npz"
    np.savez(npz_in, polar=coherent_polar, j_traces=np.array(3), k_samples=np.array(5), low_coherence_threshold=np.array(0.6))
    out_fb = tmp_path / "coh_fb.json"

    assert gt.main(["--mode", "coherence", "--input", str(npz_in), "--json-out", str(out_fb)]) == 0
    rep_fb = json.loads(out_fb.read_text(encoding="utf-8"))
    assert rep_fb["backend"] == "numpy-fallback"
    assert rep_fb["j_traces"] == 3 and rep_fb["k_samples"] == 5
    assert rep_fb["mean_coherence"] > 0.99
    assert rep_fb["low_coherence_fraction"] == 0.0

    # External delegation via parent package attribute vesuvius_core.fields.coherence
    fake_coh_sub = types.SimpleNamespace(
        coherence_maps=lambda polar, *, j_traces=5, k_samples=9: {"ratio": np.full_like(polar, 0.42, dtype=np.float64)}
    )
    fake_fields = types.ModuleType("vesuvius_core.fields")
    fake_fields.coherence = fake_coh_sub  # type: ignore[attr-defined]
    monkeypatch.delitem(sys.modules, "vesuvius_core.fields.coherence")
    monkeypatch.setitem(sys.modules, "vesuvius_core.fields", fake_fields)

    rep_ext = gt.run_triage("coherence", npz_in, tmp_path / "coh_ext.json")
    assert rep_ext["backend"] == "vesuvius_core.fields"
    assert pytest.approx(rep_ext["mean_coherence"]) == 0.42
    assert pytest.approx(rep_ext["mean_review_priority"]) == 0.58
    assert rep_ext["low_coherence_fraction"] == 1.0


def test_turn_audit_fallback_and_delegation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _block_external_packages(monkeypatch)

    cols = 36
    theta = np.linspace(0.0, 1.0, cols, endpoint=False)
    # 3 spiral turns where turn k at theta=1 connects to turn k+1 at theta=0
    outer = np.vstack([100.0 + 30.0 * (k + theta) for k in range(3)])
    # Shifted candidate + path with a sustained mid-turn jump
    candidate = np.vstack([outer[1], outer[2], outer[2] + 30.0])
    jumpy_path = outer[0].copy()
    jumpy_path[12:24] = outer[1, 12:24]

    npz_in = tmp_path / "turns.npz"
    np.savez(npz_in, outer=outer, candidate=candidate, path=jumpy_path, start=outer[0, 0], end=outer[1, 0])
    out_fb = tmp_path / "turns_fb.json"
    assert gt.main(["--mode", "turn-audit", "--input", str(npz_in), "--json-out", str(out_fb)]) == 0
    rep_fb = json.loads(out_fb.read_text(encoding="utf-8"))
    assert rep_fb["backend"] == "numpy-fallback"
    assert rep_fb["order_violations"] == 0
    assert pytest.approx(rep_fb["median_pitch"]) == 30.0
    assert rep_fb["line_alignment"]["shift"] == -1
    assert rep_fb["track_audit"]["judgeable"] is True
    assert rep_fb["track_audit"]["correct"] is True
    assert rep_fb["track_audit"]["jumps"] >= 1

    # Single-turn input (K == 1 -> unjudgeable track, supported_pairs == 0)
    single_npy = tmp_path / "single_turn.npy"
    np.save(single_npy, outer[:1])
    rep_single = gt.run_triage("turn-audit", single_npy, tmp_path / "turns_single.json")
    assert rep_single["supported_pairs"] == 0 and rep_single["median_pitch"] is None
    assert rep_single["track_audit"] == {"turn": 0, "judgeable": False}

    # External delegation to turn_placement.ordered_turns
    fake_ot = types.ModuleType("turn_placement.ordered_turns")
    fake_ot.line_error = lambda ref, cand, tol=12.0: {"shift": 0, "within": np.float64(0.95), "on_other": np.float64(0.02)}  # type: ignore[attr-defined]
    fake_ot.judge = lambda ref, s, p, e, outside=14.0: {  # type: ignore[attr-defined]
        "turn": np.int64(0),
        "judgeable": np.bool_(True),
        "correct": True,
        "jumps": 0,
        "share_near": 1.0,
    }
    monkeypatch.setitem(sys.modules, "turn_placement.ordered_turns", fake_ot)

    rep_ext = gt.run_triage("turn-audit", npz_in, tmp_path / "turns_ext.json")
    assert rep_ext["backend"] == "turn_placement"
    assert rep_ext["line_alignment"] == {"shift": 0, "within": 0.95, "on_other": 0.02}
    assert rep_ext["track_audit"]["correct"] is True and rep_ext["track_audit"]["jumps"] == 0


def test_mesh_qa_fallback_all_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _block_external_packages(monkeypatch)

    # Surfaces with one crossing (col 1: 20 <= 25), one abstention (col 2: -1), and one skipped wrap (col 0: 5 -> 35)
    surfaces = np.array([[5, 25, -1], [35, 20, 30]], dtype=np.int64)
    cost = np.full((2, 3, 45), 10.0, dtype=np.float64)
    cost[0, 0, 5] = 4.0
    cost[1, 0, 35] = 4.0
    cost[0, 0, 20] = 1.0
    cost[1, 0, 20] = 1.0

    # UV triangles:
    # 0: CCW unit right triangle (0,0)-(2,0)-(0,2)
    # 1: Flipped (CW) adjacent triangle folding back over tri 0: (0,0)-(2,0)-(0.5,1.0) -> shares vertices 0,1
    # 2: Non-adjacent overlapping triangle with distinct vertices 4,5,6 covering (0.2,0.2)-(1.2,0.2)-(0.2,1.2)
    # 3: Degenerate collinear triangle (7,8,9)
    # 4: Disjoint far-away triangle (10,11,12)
    uv = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [0.0, 2.0],
            [0.5, 1.0],
            [0.2, 0.2],
            [1.2, 0.2],
            [0.2, 1.2],
            [5.0, 5.0],
            [6.0, 5.0],
            [7.0, 5.0],
            [10.0, 10.0],
            [11.0, 10.0],
            [10.0, 11.0],
            [1.2, 1.2],
            [1.9, 1.2],
            [1.2, 1.9],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 3, 1],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
            [13, 14, 15],
        ],
        dtype=np.int64,
    )
    npz_in = tmp_path / "mesh_qa.npz"
    np.savez(npz_in, surfaces=surfaces, cost=cost, delta_min=np.array(5), faces=faces, uv=uv)
    out_fb = tmp_path / "mesh_fb.json"

    assert gt.main(["--mode", "mesh-qa", "--input", str(npz_in), "--json-out", str(out_fb), "--fallback"]) == 0
    rep = json.loads(out_fb.read_text(encoding="utf-8"))
    assert rep["backend"] == "numpy-fallback"
    assert rep["non_crossing"]["violations"] == 1
    assert rep["non_crossing"]["n_supported"] == 2
    assert rep["non_crossing"]["abstentions"] == 1
    assert rep["winding_integrality"]["violations"] == 1
    assert rep["uv_injectivity"]["n_triangles"] == 6
    assert rep["uv_injectivity"]["n_flipped"] == 1
    assert rep["uv_injectivity"]["n_degenerate"] == 1
    assert rep["uv_injectivity"]["n_adjacent_overlapping_pairs"] == 1
    assert rep["uv_injectivity"]["n_nonadjacent_overlapping_pairs"] == 2
    assert rep["uv_injectivity"]["overlap_area_fraction"] > 0.0

    # Single-row surface (K == 1) and empty UV mesh (F == 0) via JSON
    empty_json = tmp_path / "empty_mesh.json"
    empty_json.write_text(json.dumps({"surfaces": [[10, 12]], "faces": [], "uv": [[0, 0], [1, 0]]}), encoding="utf-8")
    rep_empty = gt.run_triage("mesh-qa", empty_json, tmp_path / "empty_out.json")
    assert rep_empty["non_crossing"]["coverage"] is None
    assert rep_empty["uv_injectivity"]["available"] is False


def test_mesh_qa_external_delegation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_qa = types.ModuleType("geometry_qa")
    fake_qa.non_crossing_inputs = lambda s, *, tolerance=0.0: types.SimpleNamespace(  # type: ignore[attr-defined]
        residual=np.array([0, 1], dtype=np.int8),
        n_supported=2,
        abstentions=1,
        n_possible=3,
        coverage=2.0 / 3.0,
    )
    fake_qa.winding_integrality_inputs = lambda s, c, *, delta_min=11: types.SimpleNamespace(  # type: ignore[attr-defined]
        residual=np.array([1, 0], dtype=np.int8),
        n_supported=2,
        abstentions=1,
        n_possible=3,
    )
    fake_qa.uv_injectivity = lambda f, u, *, area_tol, max_listed_pairs: types.SimpleNamespace(  # type: ignore[attr-defined]
        available=True,
        n_triangles=2,
        n_flipped=0,
        n_degenerate=0,
        n_nonadjacent_overlapping_pairs=1,
        n_adjacent_overlapping_pairs=0,
        overlap_area_fraction=0.5,
        total_uv_area=1.0,
    )
    for sub in ("geometry_qa.non_crossing", "geometry_qa.winding_integrality", "geometry_qa.uv_injectivity"):
        monkeypatch.delitem(sys.modules, sub, raising=False)
    monkeypatch.setitem(sys.modules, "geometry_qa", fake_qa)

    payload_json = tmp_path / "qa_ext.json"
    payload_json.write_text(
        json.dumps(
            {
                "surfaces": [[4, 10, -1], [20, 8, 25]],
                "cost": np.ones((2, 3, 30)).tolist(),
                "faces": [[0, 1, 2], [3, 4, 5]],
                "uv": [[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, 1]],
            }
        ),
        encoding="utf-8",
    )
    rep = gt.run_triage("mesh-qa", payload_json, tmp_path / "qa_ext_out.json")
    assert rep["backend"] == "geometry_qa"
    assert rep["non_crossing"]["violations"] == 1
    assert rep["winding_integrality"]["violations"] == 1
    assert rep["uv_injectivity"]["n_nonadjacent_overlapping_pairs"] == 1

    # Environment variable force-fallback check
    monkeypatch.setenv("HUNT_GEOMETRY_FORCE_FALLBACK", "1")
    rep_env = gt.run_triage("mesh-qa", payload_json, tmp_path / "qa_env_out.json")
    assert rep_env["backend"] == "numpy-fallback"


def test_input_validation_and_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    assert gt._import_optional("definitely_missing_vesuvius_pkg_xyz") is None

    with pytest.raises(ValueError, match="Unsupported mode"):
        gt.load_payload(tmp_path / "x.npy", "bad-mode")

    with pytest.raises(ValueError, match="does not exist"):
        gt.load_payload(tmp_path / "missing.npy", "unwrap")

    bad_ext = tmp_path / "data.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported input suffix"):
        gt.load_payload(bad_ext, "unwrap")

    bad_json = tmp_path / "list.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        gt.load_payload(bad_json, "unwrap")

    with pytest.raises(ValueError, match="positive odd integers"):
        gt.run_coherence({"polar": np.ones((4, 4)), "j_traces": 4}, force_fallback=True)

    with pytest.raises(ValueError, match="requires 'surfaces' and/or"):
        gt.run_mesh_qa({}, force_fallback=True)

    # Execute __main__ entrypoint directly via runpy
    arr_path = tmp_path / "cli_phase.npy"
    out_path = tmp_path / "cli_out.json"
    np.save(arr_path, np.zeros((4, 4), dtype=np.float64))
    monkeypatch.setattr(
        sys,
        "argv",
        ["geometry_triage.py", "--mode", "unwrap", "--input", str(arr_path), "--json-out", str(out_path), "--fallback"],
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "scripts" / "geometry_triage.py"), run_name="__main__")
    assert exc.value.code == 0
    assert out_path.is_file()
