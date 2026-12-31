"""Deterministic offline synthetic tests for kit/ladder/kit/* modules."""
from __future__ import annotations

import csv
import importlib
import json
import lzma
import os
from pathlib import Path
import pickle
import runpy
import sys
import types

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper as oh, numpy_helper as onh
import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit" / "ladder" / "kit"
SCRIPTS = ROOT / "scripts"
for _p in (str(KIT), str(SCRIPTS), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _make_synthetic_onnx(dest: Path) -> Path:
    """Create a tiny valid ONNX reader mapping (n, 1, 64, 64) -> (n, 25) probabilities."""
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.05, size=(4096, 25)).astype(np.float32)
    b = np.full(25, -2.0, dtype=np.float32)
    # Center pixels strongly activate Greek letters 0..7 and suppress blank (24)
    center_idx = [r * 64 + c for r in range(18, 46) for c in range(18, 46)]
    for k, idx in enumerate(center_idx):
        w[idx, k % 8] += 0.25
        w[idx, 24] -= 0.35
    b[24] = 2.5  # Blank wins when patch is empty

    inits = [
        onh.from_array(w, "W"),
        onh.from_array(b, "B"),
    ]
    nodes = [
        oh.make_node("Flatten", ["x"], ["flat"], axis=1),
        oh.make_node("MatMul", ["flat", "W"], ["mm"]),
        oh.make_node("Add", ["mm", "B"], ["logits"]),
        oh.make_node("Softmax", ["logits"], ["p"], axis=1),
    ]
    graph = oh.make_graph(
        nodes,
        "tiny_reader",
        [oh.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 1, 64, 64])],
        [oh.make_tensor_value_info("p", TensorProto.FLOAT, ["n", 25])],
        inits,
    )
    model = oh.make_model(
        graph,
        opset_imports=[oh.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(dest))
    return dest


@pytest.fixture(scope="module")
def synth_env(tmp_path_factory):
    """Build synthetic language assets and a tiny ONNX model in an isolated temp folder."""
    base = tmp_path_factory.mktemp("ladder_kit_env")
    lang = base / "lang"
    lang.mkdir()

    import lm

    # Omit 'Ψ' from corpus to exercise zero-count smoothing in LM and fitrow.Words
    words_herc = {
        "Ο": 8,
        "Η": 4,
        "Α": 3,
        "ΚΑ": 10,
        "ΤΟΝ": 14,
        "ΛΟΓΟΝ": 30,
        "ΛΟΓΟΣ": 25,
        "ΑΒΓΔΕ": 40,
        "ΑΒΓΔΕΖ": 35,
        "ΑΒΓΔΕΖΗ": 28,
        "ΦΙΛΟΣΟΦΙΑ": 18,
    }
    words_pers = {
        "Ο": 12,
        "Α": 6,
        "Δ": 5,
        "Σ": 4,
        "ΚΑΙ": 22,
        "ΤΩΝ": 19,
        "ΛΟΓΟΝ": 20,
        "ΛΟΓΟΣ": 16,
        "ΑΒΓΔΕ": 30,
        "ΑΒΓΔΕΖ": 25,
        "ΑΒΓΔΕΖΗ": 20,
        "ΣΤΡΑΤΗΓΟΣ": 15,
        "ΘΕΟΦΡΑΣΤΟΣ": 12,
    }
    words_data = {
        "herc": words_herc,
        "perseus": words_pers,
        "per": {"1": {"ΛΟΓΟΝ": 5, "Α": 3}},
        "big": {("ΚΑΙ", "ΤΟΝ"): 4},
    }
    with (lang / "words.pkl").open("wb") as f:
        pickle.dump(words_data, f)

    vocab_list = sorted(set(words_herc) | set(words_pers))
    with (lang / "vocab.pkl").open("wb") as f:
        pickle.dump(vocab_list, f)

    texts = [
        "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΩΑΒΓΔΕΖΗΛΟΓΟΝΦΙΛΟΣΟΦΙΑ",
        "ΚΑΙΤΟΝΛΟΓΟΝΑΒΓΔΕΖΑΣΤΡΑΤΗΓΟΣΘΕΟΦΡΑΣΤΟΣ",
    ]
    model = lm.LM(texts, [2.0, 1.0])
    with lzma.open(lang / "lm_all.pkl.xz", "wb") as f:
        pickle.dump(model, f)

    wid = {c: 2.8 for c in lm.LET}
    (lang / "wid.json").write_text(json.dumps(wid), encoding="utf-8")

    onnx_path = _make_synthetic_onnx(lang / "B2_f3.onnx")
    return {"base": base, "lang": lang, "onnx": onnx_path, "lm": model, "wid": wid}


@pytest.fixture(autouse=True)
def _activate_lang_env(monkeypatch, synth_env):
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(synth_env["lang"]))
    monkeypatch.setenv("NO_OV", "1")


def _make_row_sheet(path_v3: Path, path_v5: Path, h: int = 260, w: int = 440, mm: float = 0.05) -> None:
    """Write synthetic paired grayscale maps containing two well-spaced horizontal rows of letter blobs."""
    img3 = np.full((h, w), 25, dtype=np.uint8)
    img5 = np.full((h, w), 28, dtype=np.uint8)
    img3[:4, :] = 0
    img5[:4, :] = 0
    for ry in (75, 195):
        for cx in range(55, w - 55, 36):
            cv2.rectangle(img3, (cx - 10, ry - 14), (cx + 10, ry + 14), 235, -1)
            cv2.rectangle(img5, (cx - 9, ry - 13), (cx + 11, ry + 13), 240, -1)
    cv2.imwrite(str(path_v3), img3)
    cv2.imwrite(str(path_v5), img5)


def test_lm_module_full(tmp_path, monkeypatch, synth_env):
    import lm

    assert lm.language_dir() == synth_env["lang"]
    assert lm.language_asset("wid.json") == synth_env["lang"] / "wid.json"
    with pytest.raises(FileNotFoundError, match="Missing no_such_file.pkl"):
        lm.language_asset("no_such_file.pkl")

    monkeypatch.delenv("HUNT_LANGUAGE_DIR", raising=False)
    assert lm.language_dir() == Path(lm.__file__).resolve().parent
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(synth_env["lang"]))

    codes = lm.enc("Α?Ω")
    assert codes.tolist() == [1, 0, 24]

    m = synth_env["lm"]
    # Known context and completely unseen context (breaks early in LM.next)
    ctx = np.array([[0, 0, 0, 1, 2, 3], [23, 23, 23, 23, 23, 23]], dtype=np.int64)
    lp = m.next(ctx)
    assert lp.shape == (2, 24)
    assert np.all(np.isfinite(lp))
    assert m.score("ΑΒΓΔΕ", start=1) < 0.0

    # Default path prefers lm_all.pkl.xz in HUNT_LANGUAGE_DIR
    loaded_xz = lm.load_model(Path(lm.__file__).resolve().with_name("lm_all.pkl"))
    assert isinstance(loaded_xz, lm.LM)

    # Default path with plain lm_all.pkl only (no .xz)
    plain_dir = tmp_path / "plain_lang"
    plain_dir.mkdir()
    with (plain_dir / "lm_all.pkl").open("wb") as f:
        pickle.dump(m, f)
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(plain_dir))
    loaded_plain = lm.load_model(Path(lm.__file__).resolve().with_name("lm_all.pkl"))
    assert isinstance(loaded_plain, lm.LM)

    # Non-default lm_all.pkl falling back to sibling .pkl.xz
    other_dir = tmp_path / "other_lang"
    other_dir.mkdir()
    with lzma.open(other_dir / "lm_all.pkl.xz", "wb") as f:
        pickle.dump(m, f)
    loaded_fallback = lm.load_model(other_dir / "lm_all.pkl")
    assert isinstance(loaded_fallback, lm.LM)


def test_lad_module_full(tmp_path, monkeypatch, synth_env):
    import lad

    # Reload with and without wid.json to cover top-level WID branches
    empty_lang = tmp_path / "empty_lang"
    empty_lang.mkdir()
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(empty_lang))
    importlib.reload(lad)
    assert all(v == 3.0 for v in lad.WID.values())
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(synth_env["lang"]))
    importlib.reload(lad)
    assert all(v == 2.8 for v in lad.WID.values())

    arr = np.arange(6).reshape(2, 3)
    for o in range(4):
        assert lad.turn(arr, o).shape == (2, 3)

    # norm: small support (<200) vs normal support (>=200)
    small = np.ones((10, 10), dtype=np.float32) * 100
    assert np.all(lad.norm(small, small > 0) == 0)
    big = np.linspace(10, 250, 400, dtype=np.float32).reshape(20, 20)
    normed = lad.norm(big, np.ones((20, 20), dtype=bool))
    assert normed.dtype == np.float32 and float(normed.max()) > 0.8

    # load: mismatched sizes + mask + mirror
    p3 = tmp_path / "v3.png"
    p5 = tmp_path / "v5.png"
    pm = tmp_path / "mask.png"
    cv2.imwrite(str(p3), np.full((30, 40), 120, dtype=np.uint8))
    cv2.imwrite(str(p5), np.full((20, 30), 140, dtype=np.uint8))
    mask_img = np.full((25, 35), 255, dtype=np.uint8)
    mask_img[:, :5] = 0
    cv2.imwrite(str(pm), mask_img)
    maps, ok = lad.load({"v3w": str(p3), "v5w": str(p5), "mask": str(pm), "mirror": True})
    assert len(maps) == 2 and maps[0].shape == (20, 30) and ok.shape == (20, 30)

    # Reader: onnxruntime fallback + >64 batch + empty batch
    reader = lad.Reader(str(synth_env["onnx"]), threads=1)
    assert reader(np.zeros((0, 64, 64), dtype=np.float32)).shape == (0, 25)
    patches = np.zeros((70, 64, 64), dtype=np.float32)
    patches[:, 20:44, 20:44] = 0.9
    probs = reader(patches)
    assert probs.shape == (70, 25)

    # Reader: optional openvino stub branch
    fake_ov = types.ModuleType("openvino")

    class _FakeCore:
        def read_model(self, f):
            return ("model", f)

        def compile_model(self, model, device, cfg):
            return lambda inputs: [np.full((len(inputs["x"]), 25), 0.04, dtype=np.float32)]

    fake_ov.Core = _FakeCore
    monkeypatch.delenv("NO_OV", raising=False)
    monkeypatch.setitem(sys.modules, "openvino", fake_ov)
    ov_reader = lad.Reader(str(synth_env["onnx"]))
    assert ov_reader(np.zeros((3, 64, 64), dtype=np.float32)).shape == (3, 25)
    monkeypatch.setenv("NO_OV", "1")

    # rows, rowimg, readrow (active ink and blank), signs (_seg with t>=26 jump), shares
    v3_sheet = tmp_path / "sheet_v3.png"
    v5_sheet = tmp_path / "sheet_v5.png"
    _make_row_sheet(v3_sheet, v5_sheet)
    a_maps, ok_sheet = lad.load({"v3w": str(v3_sheet), "v5w": str(v5_sheet)})
    mean_ink = np.mean(a_maps, axis=0) / 255.0
    found_rows = lad.rows(mean_ink, ok_sheet, 0.05, angles=np.array([-2, 0, 2]), nmax=1)
    assert len(found_rows) == 1
    found_rows2 = lad.rows(mean_ink, ok_sheet, 0.05, angles=np.array([0]), nmax=4)
    assert len(found_rows2) >= 2

    # rowimg with k >= 1 (large mm) and k < 1 (small mm)
    imgs_hi, _ = lad.rowimg(a_maps, ok_sheet, 0.12, found_rows2[0], 0.9)
    assert len(imgs_hi) == 2
    F = lad.readrow(a_maps, ok_sheet, 0.05, found_rows2[0], 1.1, reader)
    assert F["P"].shape[1] == 25
    T_idx = lad.signs(F)
    assert len(T_idx) >= 3
    sh = lad.shares(F, T_idx)
    assert sh.shape == (len(T_idx), 24)

    # Blank readrow where no patches pass use=cov&ink
    blank_maps = [np.ones_like(a_maps[0]) * 5.0]
    F_blank = lad.readrow(blank_maps, ok_sheet, 0.05, found_rows2[0], 1.1, reader, dys=(0,))
    assert np.allclose(F_blank["P"][:, 24], 1.0)

    # Explicit _seg long-gap jump (t >= 26; gamma=3.5 > g=3.0 so M[48] > M[16])
    P_gap = np.full((58, 25), 1e-4, dtype=np.float32)
    P_gap[:, 24] = 0.99
    P_gap[4, 0] = 0.95
    P_gap[16, 0] = 0.95
    P_gap[48, 1] = 0.95
    seg_t = lad.signs({"P": P_gap}, gamma=3.5)
    assert 4 in seg_t and 16 in seg_t and 48 in seg_t

    # Greek.order: full=True, full=False short n, and full=False n>200 triggering refinement
    G = lad.Greek(str(synth_env["lang"] / "lm_all.pkl.xz"))
    word = "ΑΒΓΔΕΖΗ"
    q_strong = np.full((len(word), 24), 0.002, dtype=np.float64)
    for idx, ch in enumerate(word):
        q_strong[idx, lad.IX[ch]] = 0.95
    gaps = np.array([False, False, False, True, False, False, False])
    s_full = G.order([q_strong], [gaps], n=10, K=3, full=True)
    assert len(s_full[0]) == 11
    s_short = G.order([q_strong], [np.zeros(len(word), dtype=bool)], n=10, K=3, full=False)
    assert len(s_short[0]) == 11
    s_refine = G.order([q_strong], [np.zeros(len(word), dtype=bool)], n=210, K=2, full=False)
    assert len(s_refine[0]) in (201, 211)

    # vocab, cells, scramble, fitlim, words, common
    lad.VOC = None
    voc = lad.vocab()
    assert "ΑΒΓΔΕ" in voc
    assert (lad.fitlim(5), lad.fitlim(6), lad.fitlim(7)) == (-0.5, -0.7, -0.8)

    c_bounds = lad.cells(F, T_idx)
    assert len(c_bounds) == len(T_idx) + 1
    perm = lad.scramble(F, T_idx, np.random.default_rng(0))
    assert len(perm) == len(F["t"])

    LP = np.full((60, 25), -5.0, dtype=np.float64)
    for step, ch in enumerate("ΑΒΓΔΕΖ"):
        LP[5 + step * 5, lad.IX[ch]] = -0.05
    samples = [
        ("ΑΒΓΔΕΖ·ΚΑΙ", [5, 10, 15, 20, 25, 30, 36, 42, 46, 50])
        for _ in range(9)
    ] + [
        ("ΛΟΓΟΝ", [5, 10, 15, 20, 25])  # rare & poor fit -> filtered out
    ]
    w_hits = lad.words(samples, LP, th=0.7)
    assert any(h["word"] == "ΑΒΓΔΕΖ" for h in w_hits)
    comm = lad.common(samples, LP)
    assert any(item[0] == "·" and item[3] is None for item in comm)

    # _bands too small, grid None & dict, gridnew None & dict
    tiny = np.ones((6, 6), dtype=np.float32)
    assert lad._bands(tiny, tiny, 0, 3.0) is None
    assert lad._comb(tiny, tiny, [0], 3.0, [5.0])[0] < -1e8
    assert lad.grid(np.zeros((40, 40), dtype=np.float32), np.ones((40, 40), dtype=bool), 0.05, n=5) is None

    # Sheet with 3 rows and >4 spots split across left (old) and right (new) + 1 tiny noise pixel
    g_img = np.zeros((320, 500), dtype=np.float32)
    g_ok = np.ones((320, 500), dtype=bool)
    for ry in (60, 160, 260):
        g_img[ry - 10 : ry + 10, 30:210] = 0.9  # wide -> cut every 18 cells
        g_img[ry - 10 : ry + 10, 290:460] = 0.9
    g_img[10:12, 10:12] = 0.9  # < 0.25 mm^2 speck
    g_res = lad.grid(g_img, g_ok, 0.05, n=6, angles=[0], pitch=[5.0])
    assert g_res is not None and g_res["spots"] >= 6

    new_mask = np.zeros_like(g_ok)
    assert lad.gridnew(g_img, g_ok, new_mask, 0.05, n=6, angles=[0], pitch=[5.0]) is None
    new_mask[:, 250:] = True
    gn_res = lad.gridnew(g_img, g_ok, new_mask, 0.05, n=6, angles=[0], pitch=[5.0])
    assert gn_res is not None and gn_res["old"] >= 4 and gn_res["new"] >= 3


def test_nb_decoder_multiline_gap_and_runs2(synth_env):
    import lad
    import nb

    dec = nb.Dec(str(synth_env["lang"] / "lm_all.pkl.xz"), synth_env["wid"])

    # 1) Single-line long buffer with strong early and late islands separated by >=26 frames to trigger gap (-2 / '·')
    LP_gap = np.full((62, 25), -7.0, dtype=np.float64)
    LP_gap[2, lad.IX["Α"]] = 12.0
    LP_gap[10, lad.IX["Β"]] = 12.0
    LP_gap[46, lad.IX["Γ"]] = 14.0
    S_gap = dec.run(
        LP_gap,
        np.zeros(62, dtype=np.int64),
        np.full(62, 20.0),
        N=40,
        K=16,
        gap=0.5,
        brk=1e9,
        seed=1,
    )
    assert len(S_gap) == 40
    assert any("·" in s for s, _ in S_gap)

    # 2) Two-line column wrap (u near U1=57.5 at end of line 0, u near U0=2.3 at start of line 1, small brk)
    LP_wrap = np.full((50, 25), -7.0, dtype=np.float64)
    for t_pos, ch in ((4, "Α"), (13, "Β"), (22, "Γ"), (25, "Δ"), (34, "Ε"), (43, "Ζ")):
        LP_wrap[t_pos, lad.IX[ch]] = 15.0
    line_arr = np.array([0] * 25 + [1] * 25, dtype=np.int64)
    u_arr = np.concatenate([np.linspace(30.0, 57.5, 25), np.linspace(2.3, 25.0, 25)])
    S_wrap = dec.run(
        LP_wrap,
        line_arr,
        u_arr,
        N=50,
        K=20,
        gap=50.0,
        brk=0.1,
        seed=2,
    )
    assert len(S_wrap) == 50
    # Verify samples crossed from line 0 (<25) to line 1 (>=25)
    assert any(min(pos) < 25 and max(pos) >= 25 for _, pos in S_wrap if pos)

    # 3) runs2 consensus extraction
    synth_samples = [
        ("ΑΒΓΔΕΖ·ΚΛ", [4, 12, 20, 28, 36, 44, 52, 60, 68]) for _ in range(16)
    ] + [
        ("ΑΒΓΔΕ", [4, 12, 20, 28, 36]) for _ in range(4)
    ]
    r2 = nb.runs2(synth_samples, th=0.6, minL=5)
    assert any(seg[1] == "ΑΒΓΔΕΖ" for seg in r2)


def test_fitrow_module_and_cli(tmp_path, monkeypatch):
    import fitrow

    W = fitrow.Words(drop=("1",))
    assert "ΛΟΓΟΝ" in W.C
    assert len(W.inf(3)[0]) > 0
    assert isinstance(W.hosts("ΟΓΟ", "middle"), list)
    assert isinstance(W.hosts("ΓΟΝ", "end"), list)
    assert isinstance(W.hosts("ΛΟΓ", "start"), list)

    # vec, lik, shape, allowed under UPR modes
    assert fitrow.vec(np.ones(24)).sum() == 24.0
    s_iota = {"p": {"Ι": 0.92}, "strength": 0.8, "scribe_sign": 0.3}
    for mode in ("upright", "open", "letter"):
        monkeypatch.setattr(fitrow, "UPR", mode)
        assert fitrow.shape(s_iota, W.f).shape == (25,)
        assert fitrow.allowed(s_iota).shape == (24,)
    monkeypatch.setattr(fitrow, "UPR", "upright")

    assert np.all(fitrow.lik({}, W.f) == 0.0)
    assert fitrow.lik({"letters": "ϹΤ"}, W.f).shape == (24,)
    assert fitrow.lik({"eye": {"Λ": 0.9}, "letters": "ΛΑ"}, W.f).shape == (24,)
    assert fitrow.allowed0({"eye": {"Λ": 0.1}}).all()
    assert not fitrow.allowed0({"eye": {"Λ": 0.8}}).all()
    assert fitrow.allowed0({}).all()

    # rowfile: leading/trailing gaps, cuts, internal gaps, or_together, or_together_with_slot
    ann = {
        "pixel_mm": 0.05,
        "slots": [
            {"type": "gap", "mm": 2.0},
            {"type": "cut"},
            {"x0": 20, "x1": 60, "letters": {"Λ": 0.9}, "clear": True},
            {"x0": 80, "x1": 120, "reader": {"Ο": 0.85}},
            {"type": "gap", "x0": 125, "x1": 175},
            {"x0": 180, "x1": 210, "b2": {"Γ": 0.8}, "or_together_with_slot": 6},
            {"x0": 212, "x1": 240, "b2": {"Ο": 0.8}},
            {"x0": 250, "x1": 290, "letters": {"Ν": 0.9}},
            {"gap": True, "letters_missing_at_most": 1},
        ],
        "or_together": [
            {"slots": [2, 3], "letters": {"Λ": 0.7}},
            [5, 6],
        ],
    }
    variants = fitrow.rowfile(ann)
    assert len(variants) >= 2

    # room: without 'c' and with 'c' + gap
    assert fitrow.room([{"x": 1.0}, {"x": 3.0}], set()) == 0.0
    assert isinstance(
        fitrow.room(
            [{"i": 0, "c": 2.0}, {"i": 1, "c": 4.5}, {"i": 2, "filled": 1}, {"i": 3, "c": 9.5}],
            {1},
        ),
        float,
    )

    # run: too short error
    err_res = fitrow.run({"name": "short", "slots": [{"x": 1.0}]}, W, shuffles=5)
    assert "error" in err_res
    assert "needs 3 to 16 slots" in fitrow.text(err_res)

    # run: single form + mirrored
    single_row = {
        "name": "single",
        "slots": [
            {"x": 0.0, "p": {"Λ": 0.9}},
            {"x": 2.8, "p": {"Ο": 0.9}},
            {"x": 5.6, "letters": "ΓΚ"},
            {"x": 8.4},
            {"x": 11.2, "p": {"Ν": 0.8, "Σ": 0.2}},
        ],
        "mirrored": [
            {"x": 0.0, "p": {"Ν": 0.8}},
            {"x": 2.8, "p": {"Ο": 0.8}},
            {"x": 5.6, "p": {"Γ": 0.8}},
            {"x": 8.4, "p": {"Ο": 0.8}},
            {"x": 11.2, "p": {"Λ": 0.8}},
        ],
    }
    res_single = fitrow.run(single_row, W, shuffles=12)
    assert "mirrored" in res_single
    rendered = fitrow.text(res_single)
    assert "single:" in rendered and "mirrored" in rendered

    # run: multi-cut row (with gap & variants, no 'x' on slots)
    multi_row = {
        "name": "multi",
        "slots": [
            {"i": 0, "c": 0.0, "p": {"Λ": 0.9}},
            {"i": 1, "c": 2.5, "p": {"Ο": 0.9}},
            {"i": 2, "gap": [0, 1]},
            {"i": 3, "c": 7.5, "p": {"Ο": 0.9}},
            {"i": 4, "c": 10.0, "p": {"Ν": 0.9}},
        ],
    }
    res_multi = fitrow.run(multi_row, W, shuffles=10)
    assert res_multi["cuts"] == 2

    # folder() and table() + __main__ CLI paths
    hunts = tmp_path / "hunts"
    hunts.mkdir()
    valid_slots = [
        {"x0": 10 * k, "x1": 10 * k + 8, "reader": {ch: 0.9}}
        for k, ch in enumerate("ΛΟΓΟΝ")
    ]
    (hunts / "r1-stored.json").write_text(
        json.dumps({"scroll": "demo", "way_up": "stored", "slots": valid_slots}),
        encoding="utf-8",
    )
    (hunts / "r1-mirrored.json").write_text(
        json.dumps({"scroll": "demo", "way_up": "mirrored", "slots": list(reversed(valid_slots))}),
        encoding="utf-8",
    )
    (hunts / "r2-stored.json").write_text(
        json.dumps({"scroll": "demo", "way_up": "stored", "control": True, "slots": valid_slots}),
        encoding="utf-8",
    )
    (hunts / "too_short-stored.json").write_text(
        json.dumps({"slots": [{"x0": 0, "x1": 5}]}),
        encoding="utf-8",
    )
    (hunts / "malformed.json").write_text(json.dumps({"not_slots": 1}), encoding="utf-8")

    fitrow.folder(str(hunts), 0, 1, shuffles=8)
    csv_out = hunts / "r1-stored.words.csv"
    assert csv_out.is_file()
    fut = csv_out.stat().st_mtime + 30.0
    os.utime(csv_out, (fut, fut))

    # CLI folder mode (also hits mtime skip on existing .words.csv)
    monkeypatch.setattr(sys, "argv", ["fitrow.py", str(hunts), "0", "1"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT / "fitrow.py"), run_name="__main__")

    # CLI table mode
    monkeypatch.setattr(sys, "argv", ["fitrow.py", str(hunts), "table"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT / "fitrow.py"), run_name="__main__")
    assert (hunts / "WORDS.csv").is_file()

    # CLI single JSON file -> out.json
    rows_in = tmp_path / "rows_in.json"
    rows_out = tmp_path / "rows_out.json"
    rows_in.write_text(json.dumps(single_row), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["fitrow.py", str(rows_in), str(rows_out)])
    runpy.run_path(str(KIT / "fitrow.py"), run_name="__main__")
    assert rows_out.is_file()


def test_fromshares_module_and_cli(tmp_path, monkeypatch, synth_env):
    import fromshares
    import lad
    import ladder
    import nb

    assert fromshares.vec({"Α": 0.7})[0] == 0.7
    assert fromshares.vec([0.5] * 24).shape == (24,)

    orig_dec_run = nb.Dec.run
    calls = [0]

    def _fast_dec_run(self, LP, line, u, N=6, **kw):
        calls[0] += 1
        if calls[0] <= 2:
            return orig_dec_run(self, LP, line, u, N=min(N, 6), **{**kw, "K": 2})
        return [("ΑΒΓΔΕΖ", [11, 24, 38, 52, 66, 80]) for _ in range(6)]

    monkeypatch.setattr(nb.Dec, "run", _fast_dec_run)
    orig_order = lad.Greek.order
    monkeypatch.setattr(
        lad.Greek,
        "order",
        lambda self, Q, gaps, n=10, **kw: orig_order(
            self, Q, gaps, n=min(n, 10), **{**kw, "K": 2}
        ),
    )
    monkeypatch.setattr(ladder, "Greek", lad.Greek)

    G = lad.Greek(str(synth_env["lang"] / "lm_all.pkl.xz"))
    D = nb.Dec(str(synth_env["lang"] / "lm_all.pkl.xz"), synth_env["wid"])

    # Empty / short rows case
    empty_res = fromshares.climb(
        {"name": "tiny", "rows": [[{"x": 0.0, "p": {"Α": 0.8}}, {"x": 3.0, "p": {"Β": 0.8}}]]},
        G,
        D,
        n=10,
    )
    assert empty_res["order"] is None

    # 6-sign row matching ΑΒΓΔΕΖ in vocab so words() is non-empty and scramble loop runs
    strong_row = [{"x": 2.8 * i, "p": {ch: 0.98}} for i, ch in enumerate("ΑΒΓΔΕΖ")]
    doc = {"name": "demo_doc", "size": 1.0, "rows": [strong_row]}
    in_p = tmp_path / "shares_in.json"
    out_p = tmp_path / "shares_out.json"
    in_p.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["fromshares.py", str(in_p), str(out_p)])
    runpy.run_path(str(KIT / "fromshares.py"), run_name="__main__")
    parsed = json.loads(out_p.read_text(encoding="utf-8"))
    assert parsed[0]["name"] == "demo_doc"
    assert "reading" in parsed[0]["rows"][0]


def test_ladder_module_and_cli(tmp_path, monkeypatch, synth_env):
    import lad
    import ladder
    import nb

    orig_dec_run = nb.Dec.run
    l_calls = [0]

    def _fast_lad_dec(self, LP, line, u, N=6, **kw):
        l_calls[0] += 1
        if l_calls[0] <= 2:
            return orig_dec_run(self, LP, line, u, N=min(N, 6), **{**kw, "K": 2})
        return [("ΑΒΓΔΕ", [2, 6, 10, 14, 18]) for _ in range(4)]

    monkeypatch.setattr(nb.Dec, "run", _fast_lad_dec)
    orig_order = lad.Greek.order
    monkeypatch.setattr(
        lad.Greek,
        "order",
        lambda self, Q, gaps, n=8, **kw: orig_order(
            self, Q, gaps, n=min(n, 8), **{**kw, "K": 2}
        ),
    )
    orig_grid = lad.grid
    fast_grid = lambda a, ok, mm: orig_grid(a, ok, mm, n=2, angles=[0], pitch=[6.0])
    monkeypatch.setattr(lad, "grid", fast_grid)
    monkeypatch.setattr(ladder, "grid", fast_grid)

    # line() formatting branches
    sample_c = [
        ("·", 0, 1.0, None),
        ("Α", 5, 0.4, 0.8),
        ("Β", 10, 0.8, 0.01),
        ("Γ", 15, 0.8, 0.02),
        ("Δ", 20, 0.95, 0.75),
        ("Ε", 25, 0.75, 0.30),
    ]
    formatted = ladder.line(sample_c, {})
    assert "…" in formatted and "-" in formatted and "[ΒΓ]" in formatted and ladder.DOT in formatted

    reader = lad.Reader(str(synth_env["onnx"]), threads=1)
    G = lad.Greek(str(synth_env["lang"] / "lm_all.pkl.xz"))
    D = nb.Dec(str(synth_env["lang"] / "lm_all.pkl.xz"), synth_env["wid"])

    assert ladder.one([], np.ones((10, 10), bool), 0.05, reader, G, D, []) == {"rows": []}

    v3 = tmp_path / "lad_v3.png"
    v5 = tmp_path / "lad_v5.png"
    _make_row_sheet(v3, v5)
    blank_b = tmp_path / "lad_blank.png"
    b_img = np.full((260, 440), 20, dtype=np.uint8)
    cv2.imwrite(str(blank_b), b_img)

    orig_rows = lad.rows
    fast_rows = lambda a, ok, mm, **kw: orig_rows(a, ok, mm, angles=np.array([0]), **{k: v for k, v in kw.items() if k != "angles"})
    monkeypatch.setattr(lad, "rows", fast_rows)
    monkeypatch.setattr(ladder, "rows", fast_rows)

    # Exercise eye() across all 4 orientations directly
    for o_idx in range(4):
        assert len(ladder.eye({"rows": [[45, 75, 195, 75]]}, (260, 440), o_idx, 0.05)) == 1

    item_eye = {
        "key": "surf__1",
        "v3w": str(v3),
        "v5w": str(v5),
        "v3b": str(blank_b),
        "v5b": str(blank_b),
        "mm": 0.05,
        "rows": [[45, 75, 195, 75]],
    }
    res = ladder.surface(item_eye, reader, G, D, n=6)
    txt = ladder.short(res)
    assert "surf__1" in txt and "no row" in txt

    # Mock words() once inside ladder.one so the word-chance comprehension in ladder.one & short() executes
    monkeypatch.setattr(
        ladder,
        "words",
        lambda S, LP: [{"word": "ΑΒΓΔΕ", "share": 0.9, "fit": -0.2, "at": [2, 5, 8, 11, 14]}],
    )
    a_maps, ok = lad.load(item_eye)
    K_eye = ladder.eye(item_eye, ok.shape, 0, 0.05)
    one_res = ladder.one(a_maps, ok, 0.05, reader, G, D, K_eye, n=6, scr=2)
    assert one_res["rows"][0]["words"][0]["word"] == "ΑΒΓΔΕ"
    res["sides"]["written"]["as given"] = one_res
    assert "scrambled" in ladder.short(res)
    monkeypatch.setattr(ladder, "words", lad.words)

    # CLI __main__: existing file skip, normal run, and timeout break
    rel_reader = os.path.relpath(str(synth_env["onnx"])[:-5], lad.H)
    items = [
        {"key": "already_done", "v3w": str(blank_b), "v5w": str(blank_b), "mm": 0.05, "reader": rel_reader},
        {"key": "fresh_item", "v3w": str(blank_b), "v5w": str(blank_b), "mm": 0.05, "reader": rel_reader},
    ]
    items_json = tmp_path / "lad_items.json"
    items_json.write_text(json.dumps(items), encoding="utf-8")
    out_dir = tmp_path / "lad_out"
    out_dir.mkdir()
    (out_dir / "already_done.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["ladder.py", str(items_json), str(out_dir), "9999"])
    ns_lad = runpy.run_path(str(KIT / "ladder.py"), run_name="__main__")
    ns_lad["short"].__globals__.clear()
    ns_lad.clear()
    assert (out_dir / "fresh_item.json").is_file() and (out_dir / "fresh_item.txt").is_file()

    # Timeout break (tm = -1)
    out_timeout = tmp_path / "lad_timeout"
    monkeypatch.setattr(sys, "argv", ["ladder.py", str(items_json), str(out_timeout), "-1"])
    ns_lad2 = runpy.run_path(str(KIT / "ladder.py"), run_name="__main__")
    ns_lad2["short"].__globals__.clear()
    ns_lad2.clear()
    assert not (out_timeout / "fresh_item.json").exists()


def test_nextrow_readall_scrollorder_sheetorder(tmp_path, monkeypatch, synth_env):
    import gc
    import lad
    import ladder

    orig_order = lad.Greek.order

    def _fast_order(self, Q, gaps, n=20, **kw):
        m = min(n, 6)
        res = orig_order(self, Q, gaps, n=m, **{**kw, "K": 2})
        if n <= m:
            return res
        return [np.pad(r, (0, n - m), mode="edge") for r in res]

    monkeypatch.setattr(lad.Greek, "order", _fast_order)
    orig_rows = lad.rows
    fast_rows = lambda a, ok, mm, **kw: orig_rows(a, ok, mm, angles=np.array([0]), **{k: v for k, v in kw.items() if k != "angles"})
    monkeypatch.setattr(lad, "rows", fast_rows)
    monkeypatch.setattr(ladder, "rows", fast_rows)

    # --- nextrow.py ---
    nr_v3 = tmp_path / "nr_v3.png"
    nr_v5 = tmp_path / "nr_v5.png"
    # Height 480 px at mm=0.05 -> 24 mm; pitch=5.0 mm -> rows around 2.5, 7.5, 12.5, 17.5, 22.5 mm
    img = np.full((480, 240), 20, dtype=np.uint8)
    img[40:60, 20:220] = 220     # clean dark row (dark5 high, gap5 low -> 'row')
    img[140:160, 20:140] = 95    # medium ink (>=0.3, <0.5 -> 'faint row')
    img[220:280, 20:120] = 200   # dark both in row & gap -> 'dark, not a clean row'
    # y ~ 350 left at 20 -> 'no marks yet'
    cv2.imwrite(str(nr_v3), img)
    cv2.imwrite(str(nr_v5), img)

    nr_items = [
        {"scroll": "demo", "key": "demo__skip", "face": "rev", "mm": 0.05, "grid": {"chance": 0.5}},
        {
            "scroll": "demo",
            "key": "demo__s1",
            "face": "rev",
            "mm": 0.05,
            "v3w": str(nr_v3),
            "v5w": str(nr_v5),
            "grid": {"pitch": 5.0, "angle": 0.0, "first": 7.5, "chance": 0.01},
        },
    ]
    nr_json = tmp_path / "nr_items.json"
    nr_csv = tmp_path / "nr_out.csv"
    nr_json.write_text(json.dumps(nr_items), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["nextrow.py", str(nr_json), str(nr_csv), "0.05"])
    ns_nr = runpy.run_path(str(KIT / "nextrow.py"), run_name="__main__")
    ns_nr["look"].__globals__.clear()
    ns_nr.clear()
    gc.collect()
    states = {r["state"] for r in csv.DictReader(nr_csv.open(encoding="utf-8"))}
    assert states >= {"row", "faint row", "no marks yet"}

    # --- readall.py ---
    monkeypatch.setattr(lad, "H", str(synth_env["lang"]))
    monkeypatch.setattr(ladder, "H", str(synth_env["lang"]))
    ra_v3 = tmp_path / "ra_v3.png"
    ra_v5 = tmp_path / "ra_v5.png"
    _make_row_sheet(ra_v3, ra_v5, h=140, w=220)
    tiny_blank = tmp_path / "ra_tiny.png"
    cv2.imwrite(str(tiny_blank), np.full((32, 32), 20, dtype=np.uint8))

    ra_out = tmp_path / "readall_dir" / "sub"
    ra_out.mkdir(parents=True)
    (ra_out / "PHercSkip__exists.json").write_text("{}", encoding="utf-8")

    ra_list = [
        {"key": "PHercSkip__exists", "scroll": "PHercDemo", "mm": 0.05},
        {"key": "PHercDemo__broken", "scroll": "PHercDemo", "mm": 0.05},  # missing v3r -> triggers except
        {
            "key": "PHercDemo__c1",
            "scroll": "PHercDemo",
            "mm": 0.05,
            "kind": "cut",
            "ways": [0, 1],
            "nmax": 1,
            "v3f": str(tiny_blank),
            "v5f": str(tiny_blank),
            "v3r": str(ra_v3),
            "v5r": str(ra_v5),
        },
    ] + [
        {
            "key": f"PHercPad__p{i}",
            "scroll": "PHercPad",
            "mm": 0.05,
            "ways": [0],
            "nmax": 1,
            "v3f": str(tiny_blank),
            "v5f": str(tiny_blank),
            "v3r": str(tiny_blank),
            "v5r": str(tiny_blank),
        }
        for i in range(19)
    ]
    ra_json = tmp_path / "ra_list.json"
    ra_json.write_text(json.dumps(ra_list), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["readall.py", str(ra_json), str(ra_out), "0", "1"])
    ns_ra = runpy.run_path(str(KIT / "readall.py"), run_name="__main__")
    ns_ra["side"].__globals__.clear()
    ns_ra.clear()
    gc.collect()
    c1_file = ra_out / "PHercDemo__c1.json"
    assert c1_file.is_file()

    # Ensure a second cut exists for scrollorder 'only' filtering
    c2_file = ra_out / "PHercDemo__c2.json"
    c2_file.write_text(c1_file.read_text(encoding="utf-8"), encoding="utf-8")

    # --- scrollorder.py ---
    import scrollorder

    cuts_csv = tmp_path / "cuts.csv"
    cuts_csv.write_text(
        "scroll,cut,written_face\nPHercDemo,c1,rev\n800,s9,fwd\n",
        encoding="utf-8",
    )
    sides_map = scrollorder.sideof(str(cuts_csv))
    assert sides_map["PHercDemo__c1"] == "rev" and sides_map["PHerc800__s9"] == "fwd"

    r_only = scrollorder.run(
        str(ra_out),
        "PHercDemo",
        cuts=str(cuts_csv),
        n=1000,
        lm=str(synth_env["lang"] / "lm_all.pkl.xz"),
        cache=True,
        only={"PHercDemo__c1"},
    )
    assert r_only["cuts"] == 1
    # Second run via CLI exercises cache hit on c1 (matching length 1001) and computes c2
    monkeypatch.setattr(sys, "argv", ["scrollorder.py", str(ra_out), "PHercDemo", str(cuts_csv)])
    ns_so = runpy.run_path(str(KIT / "scrollorder.py"), run_name="__main__")
    ns_so["run"].__globals__.clear()
    ns_so.clear()
    gc.collect()
    assert (ra_out.parent / "order_PHercDemo.json").is_file()

    # --- sheetorder.py (top-level script via runpy.run_path) ---
    sheet_in = tmp_path / "compact_sheet.json"
    q3 = [[0.8] + [0.005] * 23, [0.005, 0.8] + [0.005] * 22, [0.005, 0.005, 0.8] + [0.005] * 21]
    sheet_in.write_text(
        json.dumps(
            {
                "rev": {"0": [{"size": 1.1, "at": [1.0, 3.8, 12.0], "q": q3}], "1": []},
                "fwd": {"0": [], "1": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["sheetorder.py", str(sheet_in)])
    ns_sh = runpy.run_path(str(KIT / "sheetorder.py"), run_name="__main__")
    ns_sh.clear()
    gc.collect()
    order_out = Path(str(sheet_in)[:-5] + ".order")
    assert order_out.is_file()
    assert len(json.loads(order_out.read_text(encoding="utf-8"))) >= 1


def _draw_scribal_signs_map(h: int = 380, w: int = 560) -> np.ndarray:
    """Create an 8-bit grayscale map at mm=0.05 containing a paragraph line, a line-end dash, and rejected blobs."""
    rng = np.random.default_rng(19)
    img = np.full((h, w), 25, dtype=np.uint8)

    # Paragraph line at x=120..200 (4.0 mm), y=130..140 (0.5 mm), clean left margin & clean inter-line gap to the right
    img[130:140, 120:200] = 225
    # Text rows above (y=55..100) and below (y=165..210), x=120..290
    for yy in range(58, 98, 12):
        for xx in range(124, 285, 16):
            img[yy : yy + 6, xx : xx + 8] = 180
    for yy in range(168, 208, 12):
        for xx in range(124, 285, 16):
            img[yy : yy + 6, xx : xx + 8] = 180

    # Line-end dash lower down at x=410..485, y=285..295 with text to its left (x=250..395, y=260..315) & clean right margin
    img[285:295, 410:485] = 225
    for yy in range(263, 313, 11):
        for xx in range(255, 392, 14):
            img[yy : yy + 6, xx : xx + 8] = int(rng.integers(170, 195))

    # Rejected components: too narrow (w=20 px = 1.0 mm < 1.9 mm) and too thick (w=60, h=40 -> t=2.0 mm > 1.35 mm)
    img[15:23, 40:60] = 210
    img[15:55, 350:410] = 210
    return img


def test_signs_and_signstep_full(tmp_path, monkeypatch):
    import signs
    import signstep

    box = signs.Box(np.ones((10, 10), dtype=np.float32))
    assert box(5, 3, 0, 4) == 0.0
    assert box(0, 4, 0, 5) == 20.0

    base_map = _draw_scribal_signs_map()
    ok = base_map > 0
    hits = signs.find(base_map, ok, 0.05, keep=0.05)
    kinds = {h["kind"] for h in hits}
    assert "paragraph line" in kinds and "line-end dash" in kinds

    # Also exercise f > 1 interpolation branch (mm = 0.06 > P = 0.05)
    hits_hi = signs.find(base_map, ok, 0.06, keep=0.05, levels=(150,))
    assert len(hits_hi) >= 1

    # signstep.load validation
    with pytest.raises(ValueError, match="8-bit grayscale"):
        signstep.load(tmp_path / "missing.png")
    rgb_p = tmp_path / "rgb.png"
    cv2.imwrite(str(rgb_p), np.zeros((16, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="8-bit grayscale"):
        signstep.load(rgb_p)

    # signstep.side validation errors
    with pytest.raises(ValueError, match="Both readers"):
        signstep.side(base_map, None, base_map, base_map, 0.05, False, 0.4, None)
    with pytest.raises(ValueError, match="one grid"):
        signstep.side(base_map, np.ones((10, 10), np.uint8), base_map, base_map, 0.05, False, 0.4, None)
    with pytest.raises(ValueError, match="mask must use the same grid"):
        signstep.side(base_map, base_map, base_map, base_map, 0.05, False, 0.4, np.ones((10, 10), np.uint8))

    clean_back = np.full_like(base_map, 20)
    full_mask = np.full_like(base_map, 255)

    # 1) numerical_pass (rotated 180 + mirrored to hit both turned & mir coordinate transforms)
    rot_mir = np.ascontiguousarray(base_map[::-1, ::-1][:, ::-1])
    pass_hits = signstep.side(rot_mir, rot_mir, clean_back, clean_back, 0.05, True, 0.4, full_mask)
    assert any(h["status"] == "numerical_pass" and h["turned"] is True for h in pass_hits)

    # 2) vetoed (opposite face also bright on the bar)
    veto_hits = signstep.side(base_map, base_map, base_map, base_map, 0.05, False, 0.4, None)
    assert any(h["status"] == "vetoed" and h["veto"] is True for h in veto_hits)

    # 3) provisional (opposite face lacks support 0 under bar)
    hole_back = clean_back.copy()
    hole_back[125:145, 115:205] = 0
    prov_hits = signstep.side(base_map, base_map, hole_back, clean_back, 0.05, False, 0.4, None)
    assert any(h["status"] == "provisional" and h["provisional"] is True for h in prov_hits)

    # 4) open (supported, not vetoed, but one reader below 0.35 on the bar)
    weak_v3 = base_map.copy()
    weak_v3[130:140, 120:200] = 80  # (80+225)/2 = 152.5 > 90, but (80-1)/254 = 0.311 < 0.35
    open_hits = signstep.side(weak_v3, base_map, clean_back, clean_back, 0.05, False, 0.2, None)
    assert any(h["status"] == "open" and not h["counts"] for h in open_hits)

    # signstep.main validation branches
    valid_json = tmp_path / "ss_items.json"
    p_v3w, p_v5w, p_v3b, p_v5b, p_msk = [
        tmp_path / f"ss_{n}.png" for n in ("v3w", "v5w", "v3b", "v5b", "msk")
    ]
    # Perturb pixel [0, 0] slightly so check_job.png_size unique-digest check passes across the 4 maps
    for idx, (pth, arr) in enumerate(
        ((p_v3w, base_map), (p_v5w, base_map), (p_v3b, clean_back), (p_v5b, clean_back), (p_msk, full_mask))
    ):
        im = arr.copy()
        im[0, 0] = 10 + idx
        cv2.imwrite(str(pth), im)

    with pytest.raises(ValueError, match="between 0 and 1"):
        signstep.main(valid_json, tmp_path / "o", 1.5)

    bad_empty = tmp_path / "empty.json"
    bad_empty.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty JSON list"):
        signstep.main(bad_empty, tmp_path / "o", 0.4)

    for bad_item, match in (
        ({"key": "../bad", "mm": 0.05, "mirror": False}, "plain filename stem"),
        ({"key": "ok", "mm": -1, "mirror": False}, "positive mm"),
        ({"key": "ok", "mm": 0.05, "mirror": False, "v3w": str(p_v3w)}, "Missing v5w"),
    ):
        bj = tmp_path / "bad_item.json"
        bj.write_text(json.dumps([bad_item]), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            signstep.main(bj, tmp_path / "o", 0.4)

    valid_json.write_text(
        json.dumps(
            [
                {
                    "key": "demo_sheet",
                    "v3w": str(p_v3w),
                    "v5w": str(p_v5w),
                    "v3b": str(p_v3b),
                    "v5b": str(p_v5b),
                    "mask": str(p_msk),
                    "mm": 0.05,
                    "mirror": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    ss_out = tmp_path / "ss_out"
    monkeypatch.setattr(sys, "argv", ["signstep.py", str(valid_json), str(ss_out), "0.4"])
    runpy.run_path(str(KIT / "signstep.py"), run_name="__main__")
    out_signs = ss_out / "demo_sheet.signs.json"
    assert out_signs.is_file()
    assert any(r["counts"] is True for r in json.loads(out_signs.read_text(encoding="utf-8")))

    # Re-running onto existing output triggers FileExistsError -> parser.error (SystemExit)
    monkeypatch.setattr(sys, "argv", ["signstep.py", str(valid_json), str(ss_out), "0.4"])
    with pytest.raises(SystemExit):
        runpy.run_path(str(KIT / "signstep.py"), run_name="__main__")
