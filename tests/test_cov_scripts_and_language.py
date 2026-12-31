"""Comprehensive offline unit tests for scripts/* and language/* modules."""
import argparse
import ctypes as ct
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import runpy
import struct
import subprocess
import sys
import tarfile
import types
import zlib

import numpy as np
import onnxruntime as rt
from PIL import Image
import pytest
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "language")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import b2_adapters
import build_assets
import check_job
import context
import onnx_pair
import prepare
import rowsearch
import search
import setup_models
import smoke


@pytest.fixture(autouse=True)
def _preserve_process_state(monkeypatch):
    """Restore umask, environment variables, and rowsearch.FAST after each test."""
    old_umask = os.umask(0o022)
    os.umask(old_umask)
    old_fast = rowsearch.FAST
    old_env = os.environ.copy()
    try:
        yield
    finally:
        os.umask(old_umask)
        rowsearch.FAST = old_fast
        for k in list(os.environ):
            if k not in old_env:
                os.environ.pop(k, None)
        for k, v in old_env.items():
            os.environ[k] = v


@pytest.fixture(scope="module")
def compiled_fast_so(tmp_path_factory):
    """Compile language/fast_search.c once into a temp folder without touching the repo tree."""
    d = tmp_path_factory.mktemp("fast_so")
    so = d / "libfast_search.so"
    subprocess.run(
        ["cc", "-O3", "-std=c99", "-shared", "-fPIC", "-o", str(so), str(ROOT / "language" / "fast_search.c"), "-lm"],
        check=True,
    )
    return so


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _make_b2_flat_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Build all 56 deterministic FP16 B2 tensors totaling 4,817,065 elements."""
    rng = np.random.default_rng(seed)

    def arr(shape, scale=0.02):
        return np.ascontiguousarray((rng.standard_normal(shape) * scale).astype("<f2"))

    def ones(n):
        return np.ones((n,), dtype="<f2")

    def zeros(n):
        return np.zeros((n,), dtype="<f2")

    widths = (48, 96, 192, 256)
    w: dict[str, np.ndarray] = {"stem": arr((5, 5, 1, 48))}
    in_c = 48
    idx = 0
    for out_c in widths:
        for _ in range(2):
            p = f"blocks.{idx}."
            w[p + "ga"] = ones(in_c)
            w[p + "ba"] = zeros(in_c)
            w[p + "a"] = arr((3, 3, in_c, out_c))
            w[p + "gb"] = ones(out_c)
            w[p + "bb"] = zeros(out_c)
            w[p + "b"] = arr((3, 3, out_c, out_c))
            if in_c != out_c:
                w[p + "s"] = arr((1, 1, in_c, out_c))
            in_c = out_c
            idx += 1
    w["w1"] = arr((2560, 384))
    w["b1"] = zeros(384)
    w["w2"] = arr((384, 25))
    w["b2"] = zeros(25)
    assert len(w) == 56
    assert sum(x.size for x in w.values()) == 4817065
    return w


def _nested_from_flat(flat: dict[str, np.ndarray]) -> dict:
    blocks = [{} for _ in range(8)]
    out: dict = {"blocks": blocks}
    for key, val in flat.items():
        if key.startswith("blocks."):
            _, idx, field = key.split(".")
            blocks[int(idx)][field] = val
        else:
            out[key] = val
    return out


def _write_b2_base_dir(base_dir: Path, folds=(0,)) -> tuple[str, dict[tuple[int, int], dict[str, np.ndarray]]]:
    """Write synthetic sharded Safetensors checkpoints + training_manifest.json into base_dir."""
    base_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    loaded: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for fold in folds:
        for letter, base_seed in (("a", 21), ("b", 31)):
            seed = base_seed + fold
            weights = _make_b2_flat_weights(seed=100 * fold + seed)
            loaded[(fold, seed)] = weights

            payload_hash = hashlib.sha256(
                b"".join(weights[k].astype("<f2", copy=False).tobytes(order="C") for k in sorted(weights))
            ).hexdigest()

            sub = base_dir / "checkpoints" / f"B2{letter}_f{fold}"
            sub.mkdir(parents=True, exist_ok=True)

            # Split w1 into two pieces across two shards to exercise split_tensors & multi-shard loading.
            w1 = weights["w1"]
            shard0_tensors = {k: v for k, v in weights.items() if k != "w1"}
            shard0_tensors["w1__part0"] = np.ascontiguousarray(w1[:1280])
            shard1_tensors = {"w1__part1": np.ascontiguousarray(w1[1280:])}

            s0_path = sub / "model-00001-of-00002.safetensors"
            s1_path = sub / "model-00002-of-00002.safetensors"
            save_file(shard0_tensors, str(s0_path))
            save_file(shard1_tensors, str(s1_path))

            weight_map = {k: s0_path.name for k in shard0_tensors}
            weight_map.update({k: s1_path.name for k in shard1_tensors})
            index_obj = {
                "weight_map": weight_map,
                "split_tensors": {"w1": {"pieces": ["w1__part0", "w1__part1"], "axis": 0}},
            }
            idx_path = sub / "model.safetensors.index.json"
            idx_path.write_text(json.dumps(index_obj), encoding="utf-8")

            checkpoints.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "index": str(idx_path.relative_to(base_dir)),
                    "index_sha256": _sha256_file(idx_path),
                    "fp16_payload_sha256": payload_hash,
                    "shards": [
                        {"file": str(s0_path.relative_to(base_dir)), "sha256": _sha256_file(s0_path)},
                        {"file": str(s1_path.relative_to(base_dir)), "sha256": _sha256_file(s1_path)},
                    ],
                }
            )
    manifest_path = base_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps({"checkpoints": checkpoints}), encoding="utf-8")
    return _sha256_file(manifest_path), loaded


def _png_chunk(kind: bytes, payload: bytes, bad_crc: bool = False) -> bytes:
    crc = zlib.crc32(payload, zlib.crc32(kind)) & 0xFFFFFFFF
    if bad_crc:
        crc ^= 0xFF
    return struct.pack(">I4s", len(payload), kind) + payload + struct.pack(">I", crc)


def _raw_gray_png(width: int = 8, height: int = 8, fill: int = 42, extra_chunks=(), color: int = 0) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    bpp = 3 if color == 2 else 1
    row_bytes = b"\x00" + bytes([fill]) * (width * bpp)
    idat = zlib.compress(row_bytes * height)
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out += _png_chunk(b"IHDR", ihdr)
    for chunk in extra_chunks:
        out += chunk
    out += _png_chunk(b"IDAT", idat)
    out += _png_chunk(b"IEND", b"")
    return bytes(out)


# ---------------------------------------------------------------------------
# 1. scripts/onnx_pair.py & 2. scripts/setup_models.py
# ---------------------------------------------------------------------------


def test_onnx_pair_export_and_inference(tmp_path):
    m0 = _nested_from_flat(_make_b2_flat_weights(1))
    m1 = _nested_from_flat(_make_b2_flat_weights(2))
    out_onnx = tmp_path / "pair.onnx"
    onnx_pair.export([m0, m1], str(out_onnx))
    assert out_onnx.is_file()

    sess = rt.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    batch = np.full((2, 1, 64, 64), 0.35, dtype=np.float32)
    probs = sess.run(None, {"x": batch})[0]
    assert probs.shape == (2, 25)
    np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-5)


def test_setup_models_build_check_and_hub_mock(tmp_path, monkeypatch):
    base_dir = tmp_path / "base"
    manifest_sha, _ = _write_b2_base_dir(base_dir, folds=(0,))
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # Pre-compute the deterministic ONNX SHA-256 produced from our synthetic fold 0 pair.
    meta = json.loads((base_dir / "training_manifest.json").read_text(encoding="utf-8"))
    by_seed = {c["seed"]: c for c in meta["checkpoints"] if c["fold"] == 0}
    models = [setup_models.unpack(base_dir, by_seed[s]) for s in (21, 31)]
    ref_onnx = tmp_path / "ref.onnx"
    onnx_pair.export(models, str(ref_onnx))
    expected_sha = setup_models.digest(ref_onnx)

    with pytest.raises(ValueError, match="Unexpected content"):
        setup_models.checked(ref_onnx, "0" * 64)

    bad_item = dict(by_seed[21], fp16_payload_sha256="f" * 64)
    with pytest.raises(ValueError, match="Original B2 parameter digest mismatch"):
        setup_models.unpack(base_dir, bad_item)

    monkeypatch.setattr(setup_models, "OUT", out_dir)
    monkeypatch.setattr(setup_models, "MANIFEST", manifest_sha)
    monkeypatch.setattr(setup_models, "HASHES", [expected_sha, "0" * 64, "0" * 64, "0" * 64])

    # Missing model with --check raises SystemExit.
    monkeypatch.setattr(sys, "argv", ["setup_models.py", "--fold", "0", "--check"])
    with pytest.raises(SystemExit, match="Missing B2_f0.onnx"):
        setup_models.main()

    # Build from --base-dir.
    monkeypatch.setattr(sys, "argv", ["setup_models.py", "--fold", "0", "--base-dir", str(base_dir)])
    setup_models.main()
    assert (out_dir / "B2_f0.onnx").is_file()

    # Re-running with --check verifies existing ONNX and exits early via `if not pending: return`.
    monkeypatch.setattr(sys, "argv", ["setup_models.py", "--fold", "0", "--check"])
    setup_models.main()

    # Build without --base-dir using mocked huggingface_hub.snapshot_download.
    out_dir_hub = tmp_path / "out_hub"
    out_dir_hub.mkdir()
    monkeypatch.setattr(setup_models, "OUT", out_dir_hub)
    hub_calls = []
    fake_hub = types.ModuleType("huggingface_hub")

    def _fake_snapshot(repo_id, revision=None, allow_patterns=None):
        hub_calls.append((repo_id, revision, allow_patterns))
        return str(base_dir)

    fake_hub.snapshot_download = _fake_snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(sys, "argv", ["setup_models.py", "--fold", "0"])
    setup_models.main()
    assert (out_dir_hub / "B2_f0.onnx").is_file()
    assert len(hub_calls) == 1 and hub_calls[0][0] == setup_models.MODEL

    # Cover `if __name__ == "__main__": main()` cleanly in-process without writing to repo OUT.
    if not (ROOT / "kit" / "ladder" / "kit" / "B2_f0.onnx").exists():
        monkeypatch.setattr(sys, "argv", ["setup_models.py", "--fold", "0", "--check"])
        with pytest.raises(SystemExit):
            runpy.run_path(str(ROOT / "scripts" / "setup_models.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 3. scripts/b2_adapters.py
# ---------------------------------------------------------------------------


def test_b2_adapters_weights_consolidate_predict_and_errors(tmp_path):
    base_dir = tmp_path / "base"
    _, loaded = _write_b2_base_dir(base_dir, folds=(0,))

    # Path traversal and checksum checks in _checked.
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected path"):
        b2_adapters._checked(base_dir.resolve(), "../outside.txt", _sha256_file(outside))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        b2_adapters._checked(base_dir.resolve(), "training_manifest.json", "0" * 64)

    weights = b2_adapters.load_weights(0, 21, root=base_dir)
    assert len(weights) == 56
    np.testing.assert_array_equal(weights["w1"], loaded[(0, 21)]["w1"])

    with pytest.raises(ValueError, match="Use a fold from 0 to 3"):
        b2_adapters.load_weights(2, 99, root=base_dir)

    # Consolidate and duplicate-output protection.
    merged = tmp_path / "merged.safetensors"
    b2_adapters.consolidate(0, 21, merged, root=base_dir)
    assert merged.is_file()
    with pytest.raises(FileExistsError):
        b2_adapters.consolidate(0, 21, merged, root=base_dir)

    # Error branches in load_weights: inconsistent inventory, incomplete shards, shape mismatch, payload mismatch.
    meta = json.loads((base_dir / "training_manifest.json").read_text(encoding="utf-8"))
    item0 = next(c for c in meta["checkpoints"] if c["fold"] == 0 and c["seed"] == 21)

    def _clone_corrupted(name: str, mutate):
        d = tmp_path / name
        d.mkdir()
        sub = d / "sub"
        sub.mkdir()
        t_all = dict(loaded[(0, 21)])
        idx, shards, payload_sha = mutate(sub, t_all)
        idx_p = sub / "index.json"
        idx_p.write_text(json.dumps(idx), encoding="utf-8")
        m = {
            "checkpoints": [
                {
                    "fold": 0,
                    "seed": 21,
                    "index": "sub/index.json",
                    "index_sha256": _sha256_file(idx_p),
                    "fp16_payload_sha256": payload_sha,
                    "shards": shards,
                }
            ]
        }
        (d / "training_manifest.json").write_text(json.dumps(m), encoding="utf-8")
        return d

    # 1) Inconsistent shard inventory (weight_map points to wrong filename)
    def _mut_inconsistent(sub, t_all):
        s_p = sub / "s0.safetensors"
        save_file(t_all, str(s_p))
        wm = {k: "wrong.safetensors" for k in t_all}
        return {"weight_map": wm}, [{"file": "sub/s0.safetensors", "sha256": _sha256_file(s_p)}], item0["fp16_payload_sha256"]

    with pytest.raises(ValueError, match="Inconsistent shard inventory"):
        b2_adapters.load_weights(0, 21, root=_clone_corrupted("inconsistent", _mut_inconsistent))

    # 2) Incomplete shard set (extra entry in weight_map not loaded)
    def _mut_incomplete(sub, t_all):
        s_p = sub / "s0.safetensors"
        save_file(t_all, str(s_p))
        wm = {k: s_p.name for k in t_all}
        wm["missing_key"] = "s1.safetensors"
        return {"weight_map": wm}, [{"file": "sub/s0.safetensors", "sha256": _sha256_file(s_p)}], item0["fp16_payload_sha256"]

    with pytest.raises(ValueError, match="Incomplete shard set"):
        b2_adapters.load_weights(0, 21, root=_clone_corrupted("incomplete", _mut_incomplete))

    # 3) Checkpoint shape mismatch
    def _mut_shape(sub, t_all):
        small = {"only": np.ones((4,), dtype="<f2")}
        s_p = sub / "s0.safetensors"
        save_file(small, str(s_p))
        return {"weight_map": {"only": s_p.name}}, [{"file": "sub/s0.safetensors", "sha256": _sha256_file(s_p)}], "0" * 64

    with pytest.raises(ValueError, match="Checkpoint shape mismatch"):
        b2_adapters.load_weights(0, 21, root=_clone_corrupted("bad_shape", _mut_shape))

    # 4) Reconstructed payload digest mismatch
    def _mut_digest(sub, t_all):
        s_p = sub / "s0.safetensors"
        save_file(t_all, str(s_p))
        wm = {k: s_p.name for k in t_all}
        return {"weight_map": wm}, [{"file": "sub/s0.safetensors", "sha256": _sha256_file(s_p)}], "0" * 64

    with pytest.raises(ValueError, match="Reconstructed weights differ"):
        b2_adapters.load_weights(0, 21, root=_clone_corrupted("bad_digest", _mut_digest))

    # predict & _features validation
    crops = np.linspace(0.0, 1.0, 2 * 64 * 64, dtype=np.float32).reshape(2, 64, 64)
    probs = b2_adapters.predict(weights, crops)
    assert probs.shape == (2, 25)
    np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-5)

    with pytest.raises(ValueError, match="Expected one or more 64 by 64 crops"):
        b2_adapters.predict(weights, np.zeros((1, 32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected finite values in \\[0,1\\]"):
        b2_adapters.predict(weights, np.full((1, 64, 64), 1.5, dtype=np.float32))


def test_b2_adapter_reader_probabilities_orientation_and_review(tmp_path, monkeypatch):
    root_dir = tmp_path / "adapter_root"
    base_dir = root_dir / "base"
    base_manifest_sha, _ = _write_b2_base_dir(base_dir, folds=(0,))

    rng = np.random.default_rng(7)
    heads_dir = root_dir / "heads"
    heads_dir.mkdir(parents=True)
    ckpts = []
    for recipe in ("pair", "single"):
        for seed_label in (29605, 29705, 29805):
            head_tensors = {
                "residual.0.weight": np.ones((768,), dtype=np.float32),
                "residual.0.bias": np.zeros((768,), dtype=np.float32),
                "residual.2.weight": (rng.standard_normal((16, 768)) * 0.01).astype(np.float32),
                "residual.2.bias": np.zeros((16,), dtype=np.float32),
                "residual.5.weight": (rng.standard_normal((50, 16)) * 0.01).astype(np.float32),
                "residual.5.bias": np.zeros((50,), dtype=np.float32),
                "scale": np.array([1.0, 0.9], dtype=np.float32),
            }
            hp = heads_dir / f"head_{recipe}_{seed_label}.safetensors"
            save_file(head_tensors, str(hp))
            ckpts.append(
                {
                    "fold": 0,
                    "recipe": recipe,
                    "seed_label": seed_label,
                    "file": str(hp.relative_to(root_dir)),
                    "sha256": _sha256_file(hp),
                }
            )

    orient_path = heads_dir / "orient_f0.safetensors"
    save_file(
        {
            "fold": np.array(0, dtype=np.int64),
            "mu": np.zeros((50,), dtype=np.float64),
            "sd": np.ones((50,), dtype=np.float64),
            "w": np.zeros((50,), dtype=np.float64),
            "bias": np.array(2.0, dtype=np.float64),
        },
        str(orient_path),
    )
    top_manifest = {
        "checkpoints": ckpts,
        "orientation": {
            "checkpoints": [
                {
                    "fold": 0,
                    "file": str(orient_path.relative_to(root_dir)),
                    "sha256": _sha256_file(orient_path),
                }
            ]
        },
    }
    top_manifest_path = root_dir / "training_manifest.json"
    top_manifest_path.write_text(json.dumps(top_manifest), encoding="utf-8")
    top_manifest_sha = _sha256_file(top_manifest_path)

    real_checked = b2_adapters._checked
    pinned_map = {
        "763b18983693e5a60fdd7eaa98f73a5dfb3e65f229eb77d933cbdcf216c2c438": top_manifest_sha,
        "dee02962ddc79cf44ad6d0fc3142fc809bac2db1a06ed77fb0f4894fbe7dbaba": base_manifest_sha,
    }
    monkeypatch.setattr(
        b2_adapters,
        "_checked",
        lambda r, p, exp: real_checked(r, p, pinned_map.get(exp, exp)),
    )

    with pytest.raises(ValueError, match="Choose fold 0 or 3"):
        b2_adapters.AdapterReader(1, recipe="pair", root=root_dir)

    reader = b2_adapters.AdapterReader(0, recipe="pair", root=root_dir)
    crops = np.full((2, 64, 64), 0.4, dtype=np.float32)
    stock, adapted = reader.probabilities(crops)
    assert stock.shape == (2, 25) and adapted.shape == (2, 25)
    np.testing.assert_allclose(adapted.sum(axis=1), [1.0, 1.0], atol=1e-5)

    orient = reader.orientation(stock)
    assert orient.shape == (2,) and np.all((orient > 0.5) & (orient < 1.0))

    with pytest.raises(ValueError, match="Expected probabilities over 25 classes"):
        b2_adapters._validate_probs(np.ones((2, 25)))

    # Construct 3-site review tensors: site 0 direct pass, site 1 rescued by paired, site 2 vetoed by reflection.
    p = np.zeros((3, 4, 3, 3, 25), dtype=np.float32)
    q = np.zeros((3, 4, 3, 3, 25), dtype=np.float32)
    p[..., 24] = 1.0
    q[..., 24] = 1.0

    # Site 0: front view strongly class 0, controls blank.
    p[0, :, :, 0, 0] = 0.80
    p[0, :, :, 0, 24] = 0.20
    q[0, :, :, 0, 0] = 0.85
    q[0, :, :, 0, 24] = 0.15

    # Site 1: front view stock 0.45 (< 0.5) on class 1, paired 0.95 -> rescued via `use` & orientation > 0.5.
    p[1, :, :, 0, 1] = 0.45
    p[1, :, :, 0, 2] = 0.20
    p[1, :, :, 0, 24] = 0.35
    q[1, :, :, 0, 1] = 0.95
    q[1, :, :, 0, 24] = 0.05

    # Site 2: front view AND reflection view=1 both call class 0 -> vetoed.
    p[2, :, :, 0, 0] = 0.80
    p[2, :, :, 0, 24] = 0.20
    p[2, :, :, 1, 0] = 0.80
    p[2, :, :, 1, 24] = 0.20

    rev = reader.review(p, q)
    assert rev["survives_controls"].tolist() == [True, True, False]

    with pytest.raises(ValueError, match="Expected aligned"):
        reader.review(p[:, :2], q[:, :2])

    single_reader = b2_adapters.AdapterReader(0, recipe="single", root=root_dir)
    with pytest.raises(ValueError, match="Review requires the paired ensemble"):
        single_reader.review(p, q)

    # Orientation fold mismatch branch
    save_file(
        {
            "fold": np.array(3, dtype=np.int64),
            "mu": np.zeros((50,), dtype=np.float64),
            "sd": np.ones((50,), dtype=np.float64),
            "w": np.zeros((50,), dtype=np.float64),
            "bias": np.array(0.0, dtype=np.float64),
        },
        str(orient_path),
    )
    top_manifest["orientation"]["checkpoints"][0]["sha256"] = _sha256_file(orient_path)
    top_manifest_path.write_text(json.dumps(top_manifest), encoding="utf-8")
    pinned_map["763b18983693e5a60fdd7eaa98f73a5dfb3e65f229eb77d933cbdcf216c2c438"] = _sha256_file(top_manifest_path)
    with pytest.raises(ValueError, match="Orientation fold mismatch"):
        b2_adapters.AdapterReader(0, recipe="pair", root=root_dir)

    # Missing adapter seed branch
    top_manifest["checkpoints"] = [c for c in ckpts if c["seed_label"] != 29805]
    top_manifest_path.write_text(json.dumps(top_manifest), encoding="utf-8")
    pinned_map["763b18983693e5a60fdd7eaa98f73a5dfb3e65f229eb77d933cbdcf216c2c438"] = _sha256_file(top_manifest_path)
    with pytest.raises(ValueError, match="Missing or duplicated adapter seed"):
        b2_adapters.AdapterReader(0, recipe="pair", root=root_dir)


# ---------------------------------------------------------------------------
# 4. scripts/check_job.py
# ---------------------------------------------------------------------------


def test_check_job_fields_png_chunks_signs_and_cli(tmp_path, monkeypatch, capsys):
    assert check_job.fold_for("PHerc. 0172") == 0
    assert check_job.fold_for("139") == 1
    assert check_job.fold_for("500p2") == 2
    assert check_job.fold_for("9B") == 2
    assert check_job.fold_for("demo") == 3
    assert check_job.finite(1.5) and not check_job.finite(True)

    # Duplicate JSON key detection via unique_object
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        json.loads('{"a": 1, "a": 2}', object_pairs_hook=check_job.unique_object)

    base_job = {
        "maps": {
            "v3": "maps/demo__v3g__{face}__{d}.png",
            "v5": "maps/demo__v5g__{face}__{d}.png",
        },
        "written": "rev",
        "back": "fwd",
        "depths": ["-8", "-4", "+0", "+4", "+8"],
        "mm": 0.04,
        "mirror": False,
        "turn": False,
        "fold": 3,
        "signs": {"pt": [4, 4], "sl": [5, 5, -1.0], "bx": [1, 1, 6, 7]},
    }
    check_job.check_fields(base_job, "demo", provisional=False)

    # Field validation rejections
    with pytest.raises(ValueError, match="Job and command disagree"):
        check_job.check_fields(dict(base_job, scroll="172"), "demo", provisional=False)
    with pytest.raises(ValueError, match="requires B2 fold 0"):
        check_job.check_fields(base_job, "172", provisional=False)
    monkeypatch.setenv("READER", "override.onnx")
    with pytest.raises(ValueError, match="Unset READER"):
        check_job.check_fields(base_job, "demo", provisional=False)
    monkeypatch.delenv("READER")
    with pytest.raises(ValueError, match="Full jobs need both readers"):
        check_job.check_fields(dict(base_job, depths=["+0"]), "demo", provisional=False)
    with pytest.raises(ValueError, match="conflicts with the filename reader tag"):
        check_job.check_fields(
            dict(base_job, maps={"v3": "maps/x__v5g__{face}__{d}.png"}),
            "demo",
            provisional=True,
        )

    # PNG chunk streamer edge cases
    p_ok = tmp_path / "ok.png"
    p_ok.write_bytes(_raw_gray_png(8, 8, fill=10))
    seen: set = set()
    assert check_job.png_size(p_ok, "m0", seen) == (8, 8)
    with pytest.raises(ValueError, match="reuses another map file"):
        check_job.png_size(p_ok, "m0_again", seen)

    p_dup_pixels = tmp_path / "dup_pixels.png"
    p_dup_pixels.write_bytes(_raw_gray_png(8, 8, fill=10))
    with pytest.raises(ValueError, match="repeats the encoded pixels"):
        check_job.png_size(p_dup_pixels, "m_dup", seen)

    with pytest.raises(ValueError, match="requires a regular file"):
        check_job.png_size(tmp_path, "dir", set())
    with pytest.raises(ValueError, match="missing, inaccessible or truncated"):
        check_job.png_size(tmp_path / "nope.png", "missing", set())

    bad_cases = [
        ("not_png", b"NOTAPNG!", "requires a PNG"),
        ("no_ihdr", b"\x89PNG\r\n\x1a\n" + _png_chunk(b"tEXt", b"abc"), "no valid PNG header"),
        (
            "dup_ihdr",
            _raw_gray_png(extra_chunks=(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0)),)),
            "duplicate PNG headers",
        ),
        ("exif", _raw_gray_png(extra_chunks=(_png_chunk(b"eXIf", b"1234"),)), "without EXIF"),
        ("rgb", _raw_gray_png(color=2), "8-bit grayscale PNG"),
        (
            "bad_crc",
            b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0), bad_crc=True),
            "failed its PNG checksum",
        ),
        (
            "no_idat",
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0))
            + _png_chunk(b"IEND", b""),
            "lacks image data",
        ),
        (
            "trunc_body",
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0))
            + struct.pack(">I4s", 10, b"IDAT")
            + b"ab",
            "is truncated",
        ),
    ]
    for name, raw, pattern in bad_cases:
        fp = tmp_path / f"{name}.png"
        fp.write_bytes(raw)
        with pytest.raises(ValueError, match=pattern):
            check_job.png_size(fp, name, set())

    # Sign validation edge cases
    with pytest.raises(ValueError, match="outside the stored grid"):
        check_job.check_signs({"bad": [9, 2]}, 8, 8)
    with pytest.raises(ValueError, match="ordered, nonempty box"):
        check_job.check_signs({"badbox": [4, 4, 4, 6]}, 8, 8)

    # Full validate() + CLI main() on provisional and mismatched-size jobs
    job_dir = tmp_path / "jobdir"
    (job_dir / "maps").mkdir(parents=True)
    prov_job = dict(
        base_job,
        scroll="demo",
        maps={"v3": "maps/demo__v3g__{face}__{d}.png"},
        depths=["+0"],
    )
    for idx, face in enumerate(("rev", "fwd"), 1):
        (job_dir / "maps" / f"demo__v3g__{face}__+0.png").write_bytes(_raw_gray_png(12, 10, fill=20 + idx))
    job_file = job_dir / "job.json"
    job_file.write_text(json.dumps(prov_job), encoding="utf-8")

    # validate() with scroll=None reads job["scroll"]
    parsed_job, parsed_size = check_job.validate(job_file, scroll=None, provisional=True)
    assert parsed_size == (12, 10) and parsed_job["fold"] == 3

    monkeypatch.setattr(sys, "argv", ["check_job.py", str(job_file), "--scroll", "demo", "--provisional"])
    check_job.main()
    assert "PROVISIONAL scouting only OK." in capsys.readouterr().out

    # Mismatched second PNG grid size triggers CLI ValueError -> parser.error
    (job_dir / "maps" / "demo__v3g__fwd__+0.png").write_bytes(_raw_gray_png(14, 10, fill=55))
    monkeypatch.setattr(sys, "argv", ["check_job.py", str(job_file), "--scroll", "demo", "--provisional"])
    with pytest.raises(SystemExit):
        check_job.main()

    # Missing job file triggers OSError -> parser.error via __main__ entry point
    monkeypatch.setattr(sys, "argv", ["check_job.py", str(tmp_path / "missing_job.json"), "--scroll", "demo"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "scripts" / "check_job.py"), run_name="__main__")


# ---------------------------------------------------------------------------
# 5. scripts/smoke.py
# ---------------------------------------------------------------------------


def test_smoke_run_verify_and_main_modes(tmp_path, monkeypatch):
    # Direct test of smoke.run success, expected failure, and unexpected exit error.
    smoke.run("-c", "raise SystemExit(0)")
    smoke.run("-c", "raise SystemExit(1)", fail=True)
    with pytest.raises(RuntimeError, match="Unexpected exit"):
        smoke.run("-c", "raise SystemExit(2)")

    # Direct test of smoke.verify success and mismatch error.
    lang_dir = tmp_path / "lang"
    lang_dir.mkdir()
    asset_file = lang_dir / "wid.json"
    asset_file.write_text("{}", encoding="utf-8")
    (lang_dir / "language-assets.json").write_text(
        json.dumps({"mode": "demo", "sha256": {"wid.json": _sha256_file(asset_file)}}),
        encoding="utf-8",
    )
    smoke.verify(lang_dir)
    asset_file.write_text('{"corrupt": 1}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Asset verification failed"):
        smoke.verify(lang_dir)

    # Reject --keep inside repo checkout via __main__ entry point.
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--keep", str(ROOT / "examples")])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "scripts" / "smoke.py"), run_name="__main__")

    # Exercise full smoke.main() both without --images (missing plan error + ok) and with --images + --keep.
    def _make_stub_run(write_plan=True, bad_control=False):
        def _stub(*args, fail=False):
            cmd = str(args[0])
            if cmd == "language/build_assets.py":
                ldir = Path(os.environ["HUNT_LANGUAGE_DIR"])
                ldir.mkdir(parents=True, exist_ok=True)
                f = ldir / "wid.json"
                f.write_text("{}", encoding="utf-8")
                (ldir / "language-assets.json").write_text(
                    json.dumps({"mode": "demo", "sha256": {"wid.json": _sha256_file(f)}}),
                    encoding="utf-8",
                )
            elif cmd == "language/context.py" and write_plan:
                scores_dir = Path(args[2])
                scores_dir.mkdir(parents=True, exist_ok=True)
                (scores_dir / "plan.json").write_text("{}", encoding="utf-8")
            elif cmd == "kit/letters/letter_rule.py" and not fail:
                target = Path(args[2])
                ctrl = {"p": [1 / 24] * 24, "readers": ["v3"] if bad_control else ["v3", "v5"], "share": 0.4}
                target.write_text(
                    json.dumps(
                        {
                            "sample": {
                                "written": ctrl,
                                "back": ctrl,
                                "mirror": ctrl,
                                "fold_checked": True,
                                "provisional": False,
                                "passes": False,
                                "status": "control_veto",
                            }
                        }
                    ),
                    encoding="utf-8",
                )

        return _stub

    monkeypatch.setattr(smoke, "run", _make_stub_run(write_plan=False))
    monkeypatch.setattr(sys, "argv", ["smoke.py"])
    with pytest.raises(RuntimeError, match="Language run produced no plan"):
        smoke.main()

    monkeypatch.setattr(smoke, "run", _make_stub_run(write_plan=True))
    monkeypatch.setattr(sys, "argv", ["smoke.py"])
    smoke.main()

    keep_ok = tmp_path / "ext_keep_ok"
    monkeypatch.setattr(smoke, "run", _make_stub_run(write_plan=True, bad_control=False))
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--images", "--keep", str(keep_ok)])
    smoke.main()
    assert (keep_ok / "job.json").is_file() and (keep_ok / "check.json").is_file()

    keep_bad = tmp_path / "ext_keep_bad"
    monkeypatch.setattr(smoke, "run", _make_stub_run(write_plan=True, bad_control=True))
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--images", "--keep", str(keep_bad)])
    with pytest.raises(RuntimeError, match="Malformed control result"):
        smoke.main()


# ---------------------------------------------------------------------------
# 6. language/rowsearch.py & 7. language/search.py
# ---------------------------------------------------------------------------


def test_rowsearch_loaders_scorers_and_controls(tmp_path, monkeypatch, compiled_fast_so):
    # 1) _load_fast() disabled by env
    monkeypatch.setenv("HUNT_DISABLE_FAST_SEARCH", "1")
    assert rowsearch._load_fast() is None
    monkeypatch.delenv("HUNT_DISABLE_FAST_SEARCH", raising=False)

    # 2) _load_fast() with no local .so: ImportError fallback vs vesuvius_core.fast_search fallback
    empty_dir = tmp_path / "no_so"
    empty_dir.mkdir()
    monkeypatch.setattr(rowsearch, "__file__", str(empty_dir / "rowsearch.py"))
    assert rowsearch._load_fast() is None

    fake_vc = types.ModuleType("vesuvius_core")
    fake_vfs = types.ModuleType("vesuvius_core.fast_search")
    fake_vfs.load_lib = lambda: "vfs_loaded"
    fake_vc.fast_search = fake_vfs
    monkeypatch.setitem(sys.modules, "vesuvius_core", fake_vc)
    monkeypatch.setitem(sys.modules, "vesuvius_core.fast_search", fake_vfs)
    assert rowsearch._load_fast() == "vfs_loaded"
    monkeypatch.delitem(sys.modules, "vesuvius_core.fast_search")
    monkeypatch.delitem(sys.modules, "vesuvius_core")

    # 3) _load_fast() with compiled libfast_search.so present beside __file__
    monkeypatch.setattr(rowsearch, "__file__", str(compiled_fast_so.with_name("rowsearch.py")))
    fast_lib = rowsearch._load_fast()
    assert fast_lib is not None

    # table() and _pack_variants() edge cases
    assert rowsearch.table(None) is None
    assert rowsearch.table({c: 1.0 for c in rowsearch.AB}) is None
    assert rowsearch.table({"Ϲ": 0.8, "Α": 0.2}) is not None
    assert rowsearch._pack_variants([]) is None
    assert rowsearch._pack_variants([[{"Α": 1.0}] * 65]) is None

    # Scorer.row and Scorer.group under pure-Python (FAST=None) including negative/out-of-range shifts & short text
    scorer = rowsearch.Scorer()
    monkeypatch.setattr(rowsearch, "FAST", None)

    short_t = np.array([0, 1], dtype=np.uint8)
    variants = [[None, {"Α": 0.9, "Β": 0.1}, {"Γ": 0.9, "Δ": 0.1}, {"Ε": 0.9, "Ζ": 0.1}], [{"Α": 0.8, "Γ": 0.2}]]
    r_short = scorer.row(variants, short_t)
    assert r_short.shape == (2,)

    single_g = [([[{"Α": 0.9, "Β": 0.1}]], 0.0, 1)]
    assert scorer.group(single_g, np.zeros(30, dtype=np.uint8)).shape == (30,)

    # Negative shift (h < 0 when l == l0 and x < x0) and huge shift (abs(h) >= n)
    multi_edge_g = [
        ([[{"Α": 0.9, "Β": 0.1}]], 30.0, 1),
        ([[{"Γ": 0.9, "Δ": 0.1}]], 0.0, 1),
        ([[{"Ε": 0.9, "Ζ": 0.1}]], 0.0, 50),
    ]
    edge_scores = scorer.group(multi_edge_g, np.zeros(40, dtype=np.uint8))
    assert np.all(edge_scores == -99.0)

    # Parity between FAST=None and FAST=fast_lib on multi-row group, plus shuffled() and truth()
    rng_np = np.random.default_rng(11)
    t_arr = rng_np.integers(0, 24, size=700, dtype=np.uint8)
    g_two = [
        ([[None, {"Ϲ": 0.85, "Α": 0.15}, {"Β": 0.9, "Γ": 0.1}]], 9.0, 1),
        ([[{"Δ": 0.8, "Ε": 0.2}, {"Ζ": 0.9, "Η": 0.1}]], 0.0, 1),
    ]
    py_group = scorer.group(g_two, t_arr)
    monkeypatch.setattr(rowsearch, "FAST", fast_lib)
    c_group = scorer.group(g_two, t_arr)
    np.testing.assert_allclose(c_group, py_group, atol=1e-5, rtol=1e-5)

    sh = rowsearch.shuffled(g_two, random.Random(5))
    assert len(sh) == 2

    pos, planted = rowsearch.truth(g_two, t_arr, random.Random(0))
    assert 0 <= pos < len(t_arr) and len(planted) == 2

    with pytest.raises(ValueError, match="Too few usable papyrus passages"):
        rowsearch.truth(g_two, np.full(500, 24, dtype=np.uint8), random.Random(0))


def test_search_numpy_and_fast_paths(monkeypatch, compiled_fast_so):
    rng = np.random.default_rng(23)
    t = rng.integers(0, 24, size=1500, dtype=np.uint8)
    st = np.array([0, 1000, 1500], dtype=np.int64)
    index = (t, st, 1000)

    # Planted 8-sign group matching t[120:128]
    planted_slots = [{rowsearch.AB[int(c)]: 0.95, rowsearch.AB[(int(c) + 1) % 24]: 0.05} for c in t[120:128]]
    g_planted = [([planted_slots], 0.0, 0)]

    # 1) Pure-Python search path on planted group (triggers dp=True)
    monkeypatch.setattr(rowsearch, "FAST", None)
    res_py = search.search(g_planted, index, deep=0.05)
    assert res_py["best_papyri"][0][1] == 120
    assert res_py["all"] is not None

    # 2) Pure-Python search path with deep=1.0 on mismatched group so za early-stop `break` triggers
    anti_slots = [{rowsearch.AB[(int(c) + 12) % 24]: 0.9, rowsearch.AB[(int(c) + 13) % 24]: 0.1} for c in t[120:125]]
    res_early = search.search([([anti_slots], 0.0, 0)], index, deep=1.0)
    assert res_early["shuffles"][1] < 199

    # 3) Compiled C99 FAST path in search.py
    monkeypatch.setattr(rowsearch, "__file__", str(compiled_fast_so.with_name("rowsearch.py")))
    monkeypatch.setattr(rowsearch, "FAST", rowsearch._load_fast())
    res_fast = search.search(g_planted, index, deep=0.05)
    assert res_fast["best_papyri"][0][1] == 120
    np.testing.assert_allclose(res_fast["papyri"][0], res_py["papyri"][0], atol=1e-4)


# ---------------------------------------------------------------------------
# 8. language/prepare.py
# ---------------------------------------------------------------------------


def _make_gz_tar(tar_path: Path, member_name: str, lines: list, as_dir: bool = False) -> str:
    with tarfile.open(tar_path, "w:") as tf:
        if as_dir:
            info = tarfile.TarInfo(name=member_name)
            info.type = tarfile.DIRTYPE
            tf.addfile(info)
        else:
            raw_jsonl = "\n".join(json.dumps(x, ensure_ascii=False) for x in lines).encode("utf-8")
            gz_bytes = gzip.compress(raw_jsonl)
            info = tarfile.TarInfo(name=member_name)
            info.size = len(gz_bytes)
            tf.addfile(info, io.BytesIO(gz_bytes))
    return _sha256_file(tar_path)


def test_prepare_archives_jsonl_validation_and_cli(tmp_path, monkeypatch):
    pap_words = ["ΑΒΓΔΕΖΗΘ"] * 60  # 480 papyrus letters (> 400 requirement)
    gen_words = ["ΙΚΛΜΝΞΟΠ"] * 20

    base_tar = tmp_path / "base.tar"
    base_sha = _make_gz_tar(
        base_tar,
        "texts.jsonl.gz",
        [["id1", "papyrus", "meta", [["sec1", pap_words]], len(pap_words)]],
    )
    extra_tar = tmp_path / "extra.tar"
    extra_sha = _make_gz_tar(
        extra_tar,
        "added.jsonl.gz",
        [["id2", "general", "meta", gen_words, len(gen_words)]],
    )

    # Archive error paths
    with pytest.raises(ValueError, match="Archive checksum differs"):
        list(prepare.records(base_tar, "0" * 64, "texts.jsonl.gz"))

    dir_tar = tmp_path / "dir.tar"
    dir_sha = _make_gz_tar(dir_tar, "texts.jsonl.gz", [], as_dir=True)
    with pytest.raises(ValueError, match="Expected a regular text file"):
        list(prepare.records(dir_tar, dir_sha, "texts.jsonl.gz"))

    bad_cnt_tar = tmp_path / "bad_cnt.tar"
    bad_cnt_sha = _make_gz_tar(
        bad_cnt_tar,
        "texts.jsonl.gz",
        [["id1", "papyrus", "meta", [["sec1", ["ΑΒ"]]], 99]],
    )
    monkeypatch.setattr(prepare, "BASE", bad_cnt_sha)
    with pytest.raises(ValueError, match="Unexpected token count"):
        list(prepare.packages(bad_cnt_tar, extra_tar))

    # Happy path via CLI with --base and --extra
    monkeypatch.setattr(prepare, "BASE", base_sha)
    monkeypatch.setattr(prepare, "EXTRA", extra_sha)

    monkeypatch.setattr(sys, "argv", ["prepare.py", "--base", str(base_tar), str(tmp_path / "bad_cli.npz")])
    with pytest.raises(SystemExit):
        prepare.main()

    pkg_index = tmp_path / "pkg_index.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare.py", "--base", str(base_tar), "--extra", str(extra_tar), str(pkg_index)],
    )
    prepare.main()
    t, s, end = prepare.load(pkg_index)
    assert end > 400 and len(t) == s[-1]

    # check() and prepare() error branches
    with pytest.raises(ValueError, match="Invalid passage index"):
        prepare.check(np.array([], dtype=np.uint8), np.array([0], dtype=np.int64), np.array([], dtype=bool))
    with pytest.raises(ValueError, match="Supply at least 400 usable papyrus letters"):
        prepare.check(
            np.zeros(50, dtype=np.uint8),
            np.array([0, 50], dtype=np.int64),
            np.array([True]),
        )
    with pytest.raises(ValueError, match="Empty document"):
        prepare.prepare([("papyrus", [""])], tmp_path / "empty.npz")
    with pytest.raises(ValueError, match="Missing papyrus documents"):
        prepare.prepare([("general", pap_words)], tmp_path / "nopap.npz")

    # documents() bad source & __main__ JSONL run with accented Greek, lunate sigma, and ~ gap
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(json.dumps({"source": "unknown", "text": "ΑΒΓ"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Choose papyrus or general"):
        list(prepare.documents(bad_jsonl))

    good_jsonl = tmp_path / "good.jsonl"
    good_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"source": "papyrus", "text": "άβγδ Ϲω ~ " + " ".join(pap_words)}, ensure_ascii=False),
                json.dumps({"source": "general", "text": " ".join(gen_words)}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    jsonl_index = tmp_path / "jsonl_index.npz"
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--jsonl", str(good_jsonl), str(jsonl_index)])
    runpy.run_path(str(ROOT / "language" / "prepare.py"), run_name="__main__")
    assert jsonl_index.is_file()


# ---------------------------------------------------------------------------
# 9. language/build_assets.py
# ---------------------------------------------------------------------------


def test_build_assets_demo_jsonl_widths_and_errors(tmp_path, monkeypatch):
    # widths() validation
    assert len(build_assets.widths(None)) == 24
    bad_w = tmp_path / "bad_wid.json"
    bad_w.write_text(json.dumps({"Α": 3.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="Give one width from 1.2 to 6.4 mm"):
        build_assets.widths(bad_w)

    good_w = tmp_path / "good_wid.json"
    good_w.write_text(json.dumps({c: 2.8 for c in rowsearch.AB}, ensure_ascii=False), encoding="utf-8")
    assert build_assets.widths(good_w)["Α"] == 2.8

    # train() validation errors
    with pytest.raises(ValueError, match="No usable Greek text"):
        build_assets.train([("papyrus", ["~", ""])])
    with pytest.raises(ValueError, match="Include a run of at least"):
        build_assets.train([("papyrus", ["ΑΒ", "~", "ΓΔ"])])
    with pytest.raises(ValueError, match="at least one token of 2 to 16 letters"):
        build_assets.train([("papyrus", ["Α"] * 10)])

    out_dir = tmp_path / "assets"

    # Reject --demo with --widths
    monkeypatch.setattr(sys, "argv", ["build_assets.py", "--demo", "--widths", str(good_w), "--output", str(out_dir)])
    with pytest.raises(SystemExit):
        build_assets.main()

    # Build demo assets
    monkeypatch.setattr(sys, "argv", ["build_assets.py", "--demo", "--output", str(out_dir)])
    build_assets.main()
    assert (out_dir / "language-assets.json").is_file()

    # Re-run without --force triggers FileExistsError -> parser.error -> SystemExit
    with pytest.raises(SystemExit):
        build_assets.main()

    # Rebuild from --jsonl + --widths + --force via __main__ entry point
    docs_jsonl = tmp_path / "docs.jsonl"
    docs_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"source": "papyrus", "text": "ΑΒΓΔ ΕΖΗΘ ΑΒΓΔ ΕΖΗΘ ~ ΙΚΛΜΝ"}, ensure_ascii=False),
                json.dumps({"source": "general", "text": "ΞΟΠΡ ΣΤΥΦ ΧΨΩΑ"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_assets.py",
            "--jsonl",
            str(docs_jsonl),
            "--widths",
            str(good_w),
            "--output",
            str(out_dir),
            "--force",
        ],
    )
    runpy.run_path(str(ROOT / "language" / "build_assets.py"), run_name="__main__")
    manifest = json.loads((out_dir / "language-assets.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "jsonl" and manifest["widths"] == "supplied"


# ---------------------------------------------------------------------------
# 10. language/context.py
# ---------------------------------------------------------------------------


def test_context_slots_rows_ladder_and_cli(tmp_path, monkeypatch):
    # canonical() and shares() validation & combinations
    assert context.canonical("Ϲ") == "Σ" and context.canonical("C") == "Σ"
    with pytest.raises(ValueError, match="Expected a Greek capital"):
        context.canonical("Z")
    with pytest.raises(ValueError, match="Use 24 weights"):
        context.shares({"p": [0.1, 0.2]})
    with pytest.raises(ValueError, match="finite and nonnegative"):
        context.shares({"p": {"Α": -0.1}})

    vec24 = [0.0] * 24
    vec24[0] = 0.7
    res24 = context.shares({"p": vec24})
    assert len(res24) == 24 and res24["Α"] == 0.7
    assert context.shares({"p": {"Α": 0.0}, "letters": "ΒΓ"}) == {"Β": 1.0, "Γ": 0.6}
    assert context.shares({"p": {"Α": 0.8, "Β": 0.2}, "letters": "Α"}) == {"Α": 0.8}
    assert context.shares({"p": {"Α": 0.8}, "letters": "ΒΓ"}) == {"Β": 1.0, "Γ": 1.0}

    # row() validation & gap variants
    with pytest.raises(ValueError, match="Expected a gap range"):
        context.row([{"gap": [5, 2]}], 0)
    with pytest.raises(ValueError, match="increasing reading order"):
        context.row([{"x": 5, "p": {"Α": 1.0}}, {"x": 2, "p": {"Β": 1.0}}], 0)
    with pytest.raises(ValueError, match="Supply 1 to 60 positions"):
        context.row([], 0)

    (variants, x0, line_no), observed = context.row(
        [{"x": 0, "p": {"Α": 0.9}}, {"gap": [0, 1]}, {"x": 6, "p": {"Β": 1.5}}],
        3,
    )
    assert len(variants) == 2 and x0 == 0.0 and line_no == 3 and len(observed) == 2

    # ladder() missing output error when subprocess produces no target file
    miss_out = tmp_path / "miss_stage"
    miss_out.mkdir()
    monkeypatch.setattr(context.subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="Missing ladder output"):
        context.ladder("fitrow", [], miss_out)

    # CLI validation errors (including __main__ entry point)
    rows_path = tmp_path / "rows.json"
    rows_path.write_text(json.dumps({"rows": []}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["context.py", str(rows_path), str(tmp_path / "o0")])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "language" / "context.py"), run_name="__main__")

    monkeypatch.setattr(sys, "argv", ["context.py", str(rows_path), str(tmp_path / "o1"), "--fit"])
    with pytest.raises(SystemExit):
        context.main()

    rows_bad_line = tmp_path / "bad_line.json"
    rows_bad_line.write_text(json.dumps({"rows": [{"line": "one", "slots": [{"x": 0, "p": {"Α": 1}}]}]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["context.py", str(rows_bad_line), str(tmp_path / "o2"), "--fit"])
    with pytest.raises(ValueError, match="Use integer line numbers"):
        context.main()

    rows_bad_mirror = tmp_path / "bad_mirror.json"
    rows_bad_mirror.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "line": 1,
                        "slots": [{"x": 3 * i, "p": {c: 0.9, "Ω": 0.1}} for i, c in enumerate("ΑΒΓΔ")],
                        "mirrored": [{"x": 0, "p": {"Α": 0.9}}],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["context.py", str(rows_bad_mirror), str(tmp_path / "o3"), "--order"])
    with pytest.raises(ValueError, match="four informative signs"):
        context.main()

    # Full context.main() run with synthetic passage index, mirrored row, joint group, fit & order stages
    rng = random.Random(17)
    seq = "".join(rng.choices(rowsearch.AB, k=1100))
    index_npz = tmp_path / "ctx_index.npz"
    prepare.prepare([("papyrus", [seq[:700]]), ("general", [seq[700:]])], index_npz)

    def _mk_slots(sub):
        return [{"x": 3 * i, "p": {c: 0.92, "Ω": 0.08}} for i, c in enumerate(sub)]

    full_rows = tmp_path / "full_rows.json"
    full_rows.write_text(
        json.dumps(
            {
                "rows": [
                    {"line": 1, "slots": _mk_slots(seq[30:34]), "mirrored": _mk_slots(seq[220:224])},
                    {"line": 2, "slots": _mk_slots(seq[50:54])},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    stage_calls = []

    def _fake_ladder_subproc(cmd, stdout=None, stderr=None, check=False, env=None):
        stage_calls.append(Path(cmd[2]).name)
        stdout.write("stage ok\n")
        Path(cmd[4]).write_text(json.dumps({"ok": True}), encoding="utf-8")

    monkeypatch.setattr(context.subprocess, "run", _fake_ladder_subproc)
    out_scores = tmp_path / "scores_out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["context.py", str(full_rows), str(out_scores), "--index", str(index_npz), "--fit", "--order"],
    )
    context.main()

    plan = json.loads((out_scores / "plan.json").read_text(encoding="utf-8"))
    assert plan["eligible_groups"] == ["r0", "r0-mirror", "r1", "joint"]
    for grp in plan["eligible_groups"]:
        assert (out_scores / f"{grp}.json").is_file()
    assert stage_calls == ["fitrow.py", "fromshares.py"]
