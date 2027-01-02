"""Unit tests for semantic 5-layer fixes: long fitrow rows, suffix-gap safety,
context.py coordinate normalization and sensitivity/control reporting,
libfast_search.so parity, and null calibration.
"""
from __future__ import annotations

import collections
import ctypes as ct
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit" / "ladder" / "kit"
LANG = ROOT / "language"

for _p in (str(KIT), str(LANG)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import context  # noqa: E402
import fitrow  # noqa: E402
import rowsearch  # noqa: E402


@pytest.fixture(scope="session")
def lang_assets_dir(tmp_path_factory) -> Path:
    """Create a hermetic synthetic language-asset directory and compile fast_search.c."""
    import pickle

    assets_dir = tmp_path_factory.mktemp("lang_assets")
    so_path = assets_dir / "libfast_search.so"
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", str(LANG / "fast_search.c"), "-o", str(so_path)],
        check=True,
    )

    rng = np.random.default_rng(7)
    base_perseus = {
        "ΦΙΛΟΣΟΦΙΑΣ": 40,
        "ΦΙΛΟΣΟΦΙΑ": 35,
        "ΛΟΓΟΣ": 120,
        "ΛΟΓΟΝ": 90,
        "ΛΟΓΟΥ": 75,
        "ΛΟΓΩΙ": 50,
        "ΑΠΟΛΟΓΕΙΤΑΙ": 30,
        "ΑΠΟΛΟΓΙΑ": 25,
        "ΚΑΙ": 500,
        "ΤΟΥ": 260,
        "ΤΟΝ": 220,
        "ΤΗΣ": 240,
        "ΤΩΝ": 210,
        "ΓΑΡ": 180,
        "ΜΕΝ": 170,
        "ΔΕ": 190,
        "ΕΙΝΑΙ": 150,
        "ΠΡΟΣ": 130,
        "ΠΕΡΙ": 140,
        "ΚΑΤΑ": 115,
        "ΟΤΙ": 110,
        "ΩΣ": 125,
        "Ο": 300,
        "Η": 280,
        "Ω": 140,
        "Α": 95,
    }
    letters = list(fitrow.LET)
    for length in range(2, 19):
        for _ in range(18):
            w = "".join(rng.choice(letters, size=length))
            base_perseus.setdefault(w, int(rng.integers(5, 45)))
    base_herc = {
        "ΦΙΛΟΣΟΦΙΑΣ": 25,
        "ΛΟΓΟΣ": 60,
        "ΛΟΓΟΝ": 45,
        "ΑΠΟΛΟΓΕΙΤΑΙ": 18,
        "ΚΑΙ": 220,
        "ΓΑΡ": 95,
        "ΠΡΟΣ": 70,
        "ΠΕΡΙ": 85,
        "ΚΑΙΓΑ": 12,
    }
    words_pkl = {
        "perseus": base_perseus,
        "herc": base_herc,
        "per": {},
        "big": {("ΛΟΓΟΣ", "ΑΠΟΛΟΓΕΙΤΑΙ"): 8, ("ΚΑΙ", "ΛΟΓΟΣ"): 20},
    }
    (assets_dir / "words.pkl").write_bytes(pickle.dumps(words_pkl))
    return assets_dir


def _make_letter_slots(text: str, step_mm: float = 3.0, prob: float = 0.85,
                       gap_at: int | None = None) -> list[dict]:
    """Build slot dicts for a Greek letter string with an optional 1-slot gap."""
    slots = []
    for i, ch in enumerate(text):
        if gap_at is not None and i == gap_at:
            slots.append({"gap": [1, 1]})
        else:
            slots.append({"x": round(i * step_mm, 2), "p": {ch: prob}})
    return slots


def _load_compiled_fast_lib(so_path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(so_path))
    ptr = ct.c_void_p
    lib.rowsum.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_long, ct.c_long, ct.c_long, ptr]
    lib.rowsum.restype = None
    lib.widen.argtypes = [ptr, ct.c_long, ptr]
    lib.widen.restype = None
    lib.together.argtypes = [ptr, ptr, ct.c_long, ptr, ptr, ct.c_int, ct.c_long, ct.c_int, ct.c_int, ptr]
    lib.together.restype = None
    lib.top_and_sum.argtypes = [ptr, ct.c_long, ct.POINTER(ct.c_double)]
    lib.top_and_sum.restype = ct.c_float
    lib.atleast.argtypes = [ptr, ct.c_long, ct.c_float]
    lib.atleast.restype = ct.c_long
    return lib


def _parse_shuffled_as_good(value: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+) of (\d+)", value)
    assert m is not None, f"Unexpected shuffled_as_good format: {value!r}"
    return int(m.group(1)), int(m.group(2))


def _synthetic_words(suf_map: dict[int, tuple], nmax: int = 18) -> fitrow.Words:
    """Create a minimal synthetic Words object without reading external assets."""
    W = fitrow.Words.__new__(fitrow.Words)
    words = {"ΛΟΓΟΣ": 20.0, "ΚΑΙ": 30.0, "Ο": 15.0}
    W.herc = dict(words)
    W.pers = dict(words)
    W.C = collections.Counter(words)
    W.N = sum(words.values())
    W.S = sum(c * len(w) for w, c in words.items())
    fr = np.full(24, 1.0, dtype=float)
    W.f = fr / fr.sum()
    W.W = {}
    for L in {len(w) for w in words}:
        D = {w: c for w, c in words.items() if len(w) == L}
        W.W[L] = (
            list(D),
            np.array([[fitrow.IX[x] for x in w] for w in D], dtype=np.int8),
            np.log(np.array(list(D.values()), dtype=float)),
        )
    W.SUF = dict(suf_map)
    W.PRE = {}
    W.INF = {}
    W.big = {}
    W.ln = {L: sum(c for w, c in words.items() if len(w) == L) / W.N for L in {len(w) for w in words}}
    return W


def _pack_words(mapping: dict[str, float], k: int) -> tuple:
    if not mapping:
        return ([], np.zeros((0, k), dtype=np.int8), np.array([], dtype=float))
    return (
        list(mapping),
        np.array([[fitrow.IX[x] for x in w] for w in mapping], dtype=np.int8),
        np.log(np.array(list(mapping.values()), dtype=float)),
    )


def test_long_row_fitrow_26_slots(monkeypatch, lang_assets_dir):
    assert (lang_assets_dir / "words.pkl").is_file()
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(lang_assets_dir))
    W = fitrow.Words(str(lang_assets_dir / "words.pkl"))
    phrase = "ΦΙΛΟΣΟΦΙΑΣΛΟΓΟΣΑΠΟΛΟΓΕΙΤΑΙ"
    assert len(phrase) == 26
    row = {
        "name": "long_26",
        "slots": _make_letter_slots(phrase, step_mm=3.0, prob=0.85, gap_at=12),
    }
    res = fitrow.run(row, W, shuffles=200, seed=0)
    assert "error" not in res
    assert res["slots"] == 26
    assert res["open_slots"] == 1
    hits, total = _parse_shuffled_as_good(res["shuffled_as_good"])
    assert total == 200
    assert hits <= 5
    assert (hits + 1) / (total + 1) < 0.03


def test_fitrow_suffix_gap_safety():
    rng = np.random.default_rng(11)
    # Case 1: missing intermediate k=2, present k=1,3,4 (parts[k-1] would IndexError).
    suf_missing = {
        1: _pack_words({"Σ": 10.0, "Ο": 8.0}, 1),
        3: _pack_words({"ΓΟΣ": 5.0}, 3),
        4: _pack_words({"ΟΓΟΣ": 4.0}, 4),
    }
    W1 = _synthetic_words(suf_missing)
    E1 = rng.normal(0.0, 0.5, size=(6, 24))
    O1, R1, wt1 = fitrow.fit(E1, W1, best=10, keep=10)
    assert isinstance(O1, list) and isinstance(R1, list) and np.isfinite(wt1)

    # Case 2: empty W.SUF[k] at intermediate length plus n=18 with suffix at k=18.
    suf_empty_and_long = {
        1: _pack_words({"Σ": 10.0}, 1),
        2: _pack_words({}, 2),
        18: _pack_words({"ΦΙΛΟΣΟΦΙΑΣΑΠΟΛΟΓΕΙ": 3.0}, 18),
    }
    W2 = _synthetic_words(suf_empty_and_long)
    E2 = rng.normal(0.0, 0.5, size=(18, 24))
    O2, R2, wt2 = fitrow.fit(E2, W2, best=10, keep=10)
    assert isinstance(O2, list) and isinstance(R2, list) and np.isfinite(wt2)


def test_context_sub_005mm_ties_and_reversals():
    # Exact rounding tie at x=12.4
    _, obs_tie = context.row(
        [
            {"x": 12.4, "p": {"Α": 0.9}},
            {"x": 12.4, "p": {"Β": 0.9}},
            {"x": 12.4, "p": {"Γ": 0.9}},
        ],
        0,
    )
    xs_tie = [s["x"] for s in obs_tie]
    assert xs_tie[0] < xs_tie[1] < xs_tie[2]
    assert xs_tie[2] - xs_tie[0] < 0.05

    # Sub-0.05 mm rounding inversion (12.40 -> 12.37)
    _, obs_jit = context.row(
        [
            {"x": 12.40, "p": {"Α": 0.9}},
            {"x": 12.37, "p": {"Β": 0.9}},
            {"x": 15.0, "p": {"Γ": 0.9}},
        ],
        0,
    )
    xs_jit = [s["x"] for s in obs_jit]
    assert xs_jit[0] < xs_jit[1] < xs_jit[2]
    assert xs_jit[1] - xs_jit[0] < 0.05

    # Genuine reversals (> 0.05 mm) still raise
    with pytest.raises(ValueError, match="increasing reading order"):
        context.row(
            [{"x": 12.4, "p": {"Α": 0.9}}, {"x": 12.2, "p": {"Β": 0.9}}],
            0,
        )
    with pytest.raises(ValueError, match="increasing reading order"):
        context.row(
            [{"x": 12.4, "p": {"Α": 0.9}}, {"x": 12.34, "p": {"Β": 0.9}}],
            0,
        )


def test_context_reading_direction_decreasing_cm(tmp_path, lang_assets_dir):
    slots_cm = [
        {"cm": 12.5, "p": {"Λ": 0.9}},
        {"cm": 12.2, "p": {"Ο": 0.9}},
        {"gap": [0, 1]},
        {"cm": 11.6, "p": {"Γ": 0.9}},
    ]
    (_, x0, _), observed = context.row(slots_cm, 1, reading_direction="decreasing_cm")
    xs = [s["x"] for s in observed]
    assert x0 == pytest.approx(0.0)
    assert xs == pytest.approx([0.0, 3.0, 9.0])

    # Also accepts decreasing cm stored in "x"
    slots_x_cm = [
        {"x": 10.0, "p": {"Α": 0.9}},
        {"x": 9.7, "p": {"Β": 0.9}},
        {"x": 9.4, "p": {"Γ": 0.9}},
    ]
    _, obs_x = context.row(slots_x_cm, 2, reading_direction="decreasing_cm")
    assert [s["x"] for s in obs_x] == pytest.approx([0.0, 3.0, 6.0])

    # Increasing cm violates decreasing_cm
    with pytest.raises(ValueError, match="increasing reading order"):
        context.row(
            [{"cm": 10.0, "p": {"Α": 0.9}}, {"cm": 10.3, "p": {"Β": 0.9}}],
            0,
            reading_direction="decreasing_cm",
        )

    # CLI integration with reading_direction in JSON
    rows_json = tmp_path / "dec_cm.json"
    out_dir = tmp_path / "dec_out"
    rows_json.write_text(
        json.dumps(
            {
                "reading_direction": "decreasing_cm",
                "rows": [
                    {
                        "line": 0,
                        "slots": [
                            {"cm": 5.0, "p": {"Λ": 0.9}},
                            {"cm": 4.7, "p": {"Ο": 0.9}},
                            {"cm": 4.4, "p": {"Γ": 0.9}},
                            {"cm": 4.1, "p": {"Ο": 0.9}},
                            {"cm": 3.8, "p": {"Ν": 0.9}},
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    env = dict(os.environ, HUNT_LANGUAGE_DIR=str(lang_assets_dir))
    subprocess.run(
        [sys.executable, "-B", str(LANG / "context.py"), str(rows_json), str(out_dir), "--fit"],
        check=True,
        env=env,
    )
    fit_out = json.loads((out_dir / "fitrow.out.json").read_text(encoding="utf-8"))
    assert len(fit_out) == 1 and "error" not in fit_out[0]


def test_context_omit_weakest_layer_b(tmp_path, lang_assets_dir):
    rows_json = tmp_path / "omit_rows.json"
    out_dir = tmp_path / "omit_out"
    # Slot index 2 ('Γ', 0.35) is clearly the weakest informative slot in r0.
    # r1 has only 3 informative slots so omitting one leaves 2 (< 3), ineligible.
    rows_json.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "line": 1,
                        "slots": [
                            {"x": 0.0, "p": {"Λ": 0.92}},
                            {"x": 3.0, "p": {"Ο": 0.88}},
                            {"x": 6.0, "p": {"Γ": 0.35, "Κ": 0.25}},
                            {"x": 9.0, "p": {"Ο": 0.90}},
                            {"x": 12.0, "p": {"Ν": 0.85}},
                        ],
                    },
                    {
                        "line": 2,
                        "slots": [
                            {"x": 0.0, "p": {"Κ": 0.90}},
                            {"x": 3.0, "p": {"Α": 0.85}},
                            {"x": 6.0, "p": {"Ι": 0.70}},
                        ],
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    env = dict(os.environ, HUNT_LANGUAGE_DIR=str(lang_assets_dir))
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(LANG / "context.py"),
            str(rows_json),
            str(out_dir),
            "--fit",
            "--omit-weakest",
        ],
        check=True,
        env=env,
    )
    full_out = json.loads((out_dir / "fitrow.out.json").read_text(encoding="utf-8"))
    omit_path = out_dir / "fitrow_omit_weakest.out.json"
    assert omit_path.is_file()
    omit_out = json.loads(omit_path.read_text(encoding="utf-8"))
    assert len(omit_out) == 1
    assert omit_out[0]["name"] == "r0"
    assert omit_out[0]["slots"] == full_out[0]["slots"]
    assert omit_out[0]["open_slots"] == full_out[0]["open_slots"] + 1
    omit_in = json.loads((out_dir / "fitrow_omit_weakest.json").read_text(encoding="utf-8"))
    assert "p" not in omit_in[0]["slots"][2]
    assert "p" in omit_in[0]["slots"][0]


def test_context_controls_summary(tmp_path, lang_assets_dir):
    def _mk_row(word: str, line: int, control: str | None = None) -> dict:
        d = {"line": line, "slots": _make_letter_slots(word, step_mm=3.0, prob=0.85)}
        if control is not None:
            d["control"] = control
        return d

    # All three control kinds present: mirror (via row.mirrored + control), back, backwards.
    rows_json = tmp_path / "ctrl_rows.json"
    out_dir = tmp_path / "ctrl_out"
    primary = _mk_row("ΛΟΓΟΣ", 0)
    primary["mirrored"] = _make_letter_slots("ΣΟΓΟΛ", step_mm=3.0, prob=0.85)
    rows_json.write_text(
        json.dumps(
            {
                "rows": [
                    primary,
                    _mk_row("ΚΑΙΓΑ", 1, control="back"),
                ],
                "controls": {
                    "backwards": [_mk_row("ΣΟΓΟΛ", 2)],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    env = dict(os.environ, HUNT_LANGUAGE_DIR=str(lang_assets_dir))
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(LANG / "context.py"),
            str(rows_json),
            str(out_dir),
            "--fit",
            "--controls",
        ],
        check=True,
        env=env,
    )
    summary_path = out_dir / "controls_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(summary["present_kinds"]) == {"mirror", "back", "backwards"}
    assert summary["missing_kinds"] == []
    assert summary["total_controls"] == 3
    for kind in ("mirror", "back", "backwards"):
        entry = summary["kinds"][kind]
        assert entry["count"] == 1
        assert "fit_summary" in entry["rows"][0]
        assert "greek_weight" in entry["rows"][0]["fit_summary"]

    # Partial control set reports missing kinds cleanly without --fit.
    partial_json = tmp_path / "ctrl_partial.json"
    partial_out = tmp_path / "ctrl_partial_out"
    partial_json.write_text(
        json.dumps({"rows": [_mk_row("ΚΑΙΓΑ", 0, control="back")]}, ensure_ascii=False),
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(LANG / "context.py"),
            str(partial_json),
            str(partial_out),
            "--controls",
        ],
        check=True,
        env=env,
    )
    p_sum = json.loads((partial_out / "controls_summary.json").read_text(encoding="utf-8"))
    assert p_sum["present_kinds"] == ["back"]
    assert p_sum["missing_kinds"] == ["mirror", "backwards"]


def test_libfast_search_parity_with_numpy(monkeypatch, lang_assets_dir):
    so_path = lang_assets_dir / "libfast_search.so"
    assert so_path.is_file()
    lib = _load_compiled_fast_lib(so_path)
    rng = np.random.default_rng(42)
    t = rng.integers(0, 25, size=1000, dtype=np.uint8)

    v1 = [
        {"Α": 0.9, "Λ": 0.2},
        {"Ϲ": 0.8, "Ε": 0.3},
        None,
        {c: 1.0 for c in rowsearch.AB},  # uniform slot ignored by table()
        {"Ο": 0.7, "Θ": 0.4},
        {"Ν": 0.85, "Μ": 0.15},
    ]
    v2 = [
        {"Α": 0.9, "Λ": 0.2},
        {"Ϲ": 0.8, "Ε": 0.3},
        {"Ο": 0.7, "Θ": 0.4},
        {"Ν": 0.85, "Μ": 0.15},
    ]
    g = [
        ([v1, v2], 0.0, 0),
        ([[{"Κ": 0.9}, {"Α": 0.8}, {"Ι": 0.7}, {"Γ": 0.6}]], 6.0, 1),
        ([[{"Τ": 0.85}, {"Ο": 0.75}, {"Ν": 0.9}, {"Σ": 0.5}]], 3.0, 2),
    ]

    scorer = rowsearch.Scorer()
    monkeypatch.setattr(rowsearch, "FAST", None)
    row_np = scorer.row([v1, v2], t)
    grp_np = scorer.group(g, t)

    monkeypatch.setattr(rowsearch, "FAST", lib)
    row_c = scorer.row([v1, v2], t)
    grp_c = scorer.group(g, t)

    assert float(np.max(np.abs(row_c - row_np))) < 1e-4
    assert float(np.max(np.abs(grp_c - grp_np))) < 1e-4

    # top_and_sum / atleast parity
    vc = np.ascontiguousarray(grp_c, dtype=np.float32)
    acc = ct.c_double(0.0)
    top_c = float(lib.top_and_sum(vc.ctypes.data, len(vc), ct.byref(acc)))
    assert abs(top_c - float(grp_np.max())) < 1e-4
    np_sum = float(np.exp2(grp_np, dtype=np.float64).sum())
    assert abs(acc.value - np_sum) / max(np_sum, 1.0) < 1e-4
    cnt_c = int(lib.atleast(vc.ctypes.data, len(vc), ct.c_float(top_c - 0.5)))
    cnt_np = int((grp_np >= float(grp_np.max()) - 0.5).sum())
    assert cnt_c == cnt_np


def test_null_calibration_fitrow_40_random_rows(monkeypatch, lang_assets_dir):
    monkeypatch.setenv("HUNT_LANGUAGE_DIR", str(lang_assets_dir))
    W = fitrow.Words(str(lang_assets_dir / "words.pkl"))
    rng = np.random.default_rng(2027)
    n_rows = 40
    false_positives = 0
    for i in range(n_rows):
        length = int(rng.integers(6, 9))
        letters = rng.choice(list(fitrow.LET), size=length, replace=True, p=W.f)
        slots = []
        for k, ch in enumerate(letters):
            p_main = float(rng.uniform(0.65, 0.90))
            alt = str(rng.choice(list(fitrow.LET), p=W.f))
            p_map = {str(ch): round(p_main, 3)}
            if alt != ch:
                p_map[alt] = round(1.0 - p_main, 3)
            slots.append({"x": round(k * 3.0, 1), "p": p_map})
        res = fitrow.run({"name": f"null_{i}", "slots": slots}, W, shuffles=100, seed=100 + i)
        hits, total = _parse_shuffled_as_good(res["shuffled_as_good"])
        p_val = (hits + 1) / (total + 1)
        if p_val <= 0.05:
            false_positives += 1
    fpr = false_positives / n_rows
    assert fpr <= 0.10, f"Empirical FPR too high: {false_positives}/{n_rows} ({fpr:.3f})"
