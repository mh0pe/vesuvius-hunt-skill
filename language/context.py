"""Test frozen rows for word fit, letter order or parallels in a local index."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import prepare
from rowsearch import AB
from search import search

KIT = Path(__file__).resolve().parents[1] / "kit" / "ladder" / "kit"
CONTROL_KINDS = ("mirror", "back", "backwards")
TIE_TOL_MM = 0.05
TIE_NUDGE_MM = 1e-4


def canonical(c):
    if c in ("Ϲ", "ϲ", "C"):
        return "Σ"
    if c not in AB or len(c) != 1:
        raise ValueError("Expected a Greek capital")
    return c


def shares(slot):
    raw = slot.get("p", {})
    if isinstance(raw, list):
        if len(raw) != 24:
            raise ValueError("Use 24 weights in alphabet order")
        raw = dict(zip(AB, raw))
    p = {canonical(c): float(v) for c, v in raw.items()}
    if any(v < 0 or not math.isfinite(v) for v in p.values()):
        raise ValueError("Weights must be finite and nonnegative")
    if not sum(p.values()):
        p = {}
    letters = [canonical(c) for c in slot.get("letters", "")]
    if p and letters:
        return {c: p[c] for c in letters if c in p} or dict.fromkeys(letters, 1.)
    return p or {c: .6 if i else 1. for i, c in enumerate(letters)}


def _control_kind(value):
    if isinstance(value, str):
        kind = value.strip().lower()
        if kind == "mirrored":
            return "mirror"
        if kind in CONTROL_KINDS:
            return kind
    return None


def _cm_values(slots):
    return [float(s["cm"] if "cm" in s else s["x"]) for s in slots if "gap" not in s and ("cm" in s or "x" in s)]


def normalize_slots(slots, reading_direction="increasing_mm", cm_max=None):
    direction = reading_direction or "increasing_mm"
    if direction not in ("increasing_mm", "decreasing_cm"):
        raise ValueError(f"Unsupported reading_direction: {reading_direction}")
    origin = None
    if direction == "decreasing_cm":
        raw_vals = [float(s["cm"] if "cm" in s else s["x"]) for s in slots if "gap" not in s]
        if any(not math.isfinite(v) for v in raw_vals):
            raise ValueError("Give positions in increasing reading order")
        if raw_vals:
            origin = max(raw_vals) if cm_max is None else float(cm_max)
            if not math.isfinite(origin):
                raise ValueError("Give positions in increasing reading order")
    normalized = []
    prev = None
    for slot in slots:
        if "gap" in slot:
            normalized.append(dict(slot))
            continue
        if direction == "decreasing_cm":
            raw = float(slot["cm"] if "cm" in slot else slot["x"])
            x = (origin - raw) * 10.0
        else:
            x = float(slot["x"])
        if not math.isfinite(x):
            raise ValueError("Give positions in increasing reading order")
        if prev is not None and x <= prev:
            if prev - x > TIE_TOL_MM + 1e-9:
                raise ValueError("Give positions in increasing reading order")
            x = prev + TIE_NUDGE_MM
        prev = x
        item = dict(slot)
        item["x"] = x
        normalized.append(item)
    return normalized


def omit_weakest_slot(slots):
    candidates = []
    for idx, slot in enumerate(slots):
        if "gap" in slot:
            continue
        p = shares(slot)
        if not p:
            continue
        scale = max(1., sum(p.values()))
        conf = max(v / scale for v in p.values())
        strength = slot.get("strength")
        score = float(strength) * conf if strength is not None else conf
        candidates.append((score, idx))
    if len(candidates) < 4:
        return None, None
    score, weak_idx = min(candidates)
    masked = [
        ({k: v for k, v in s.items() if k in ("x", "i")} if idx == weak_idx else dict(s))
        for idx, s in enumerate(slots)
    ]
    return masked, dict(slot_index=weak_idx, x=slots[weak_idx].get("x"), weight=round(score, 6))


def row(slots, line, reading_direction="increasing_mm", cm_max=None):
    norm = normalize_slots(slots, reading_direction=reading_direction, cm_max=cm_max)
    variants = [[]]
    observed = []
    x0 = None
    for slot in norm:
        if "gap" in slot:
            gap = slot["gap"]
            if (not isinstance(gap, list) or len(gap) != 2 or any(type(k) != int for k in gap)
                    or not 0 <= gap[0] <= gap[1] <= 60):
                raise ValueError("Expected a gap range within 0 to 60")
            variants = [v + [None] * k for v in variants for k in sorted(set(gap))][:4]
            continue
        x = slot["x"]
        if x0 is None:
            x0 = x
        p = shares(slot)
        for v in variants:
            v.append(p)
        if p:
            scale = max(1., sum(p.values()))
            observed.append(dict(x=x, p={c: v / scale for c, v in p.items()}))
    if x0 is None or max(map(len, variants)) > 60:
        raise ValueError("Supply 1 to 60 positions per row, including gaps")
    return (variants, x0, line), observed


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def ladder(script, data, out, name=None):
    stem = name or script
    source = out / (stem + ".json")
    save(source, data)
    target = out / (stem + ".out.json")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.setdefault("NUMBA_CACHE_DIR", str(out.resolve() / "numba-cache"))
    with (out / (stem + ".log")).open("x") as log:
        subprocess.run([sys.executable, "-B", str(KIT / (script + ".py")), str(source),
                        str(target)], stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
    if not target.is_file():
        raise RuntimeError("Missing ladder output. Inspect the private stage log.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index", type=Path, help="prepared passage index")
    parser.add_argument("--fit", action="store_true", help="run the ladder word fitter")
    parser.add_argument("--order", action="store_true", help="run the ladder order check")
    parser.add_argument("--all", action="store_true", help="scan the full index for every eligible group")
    parser.add_argument("--omit-weakest", action="store_true",
                        help="run Layer B fitrow omitting the weakest informative slot per eligible row")
    parser.add_argument("--controls", action="store_true",
                        help="summarize mirror, back, and backwards control rows in controls_summary.json")
    a = parser.parse_args()
    if not (a.index or a.fit or a.order or a.omit_weakest or a.controls) or (a.all and not a.index):
        parser.error("Select --fit, --order, --index, --omit-weakest or --controls. "
                     "The --all option requires --index.")
    frozen = a.rows.read_bytes()
    data = json.loads(frozen)
    rows = data["rows"]
    if not rows:
        parser.error("No rows supplied")
    top_dir = data.get("reading_direction") or "increasing_mm"
    surface_cm_max = None
    if top_dir == "decreasing_cm":
        all_cm = []
        for r in rows:
            if (r.get("reading_direction") or top_dir) == "decreasing_cm":
                all_cm.extend(_cm_values(r["slots"]))
            if r.get("mirrored") and (r.get("mirrored_reading_direction") or r.get("reading_direction") or top_dir) == "decreasing_cm":
                all_cm.extend(_cm_values(r["mirrored"]))
        if isinstance(data.get("controls"), dict):
            for ctrl_rows in data["controls"].values():
                for cr in ctrl_rows:
                    if (cr.get("reading_direction") or top_dir) == "decreasing_cm":
                        all_cm.extend(_cm_values(cr["slots"]))
        if all_cm and all(math.isfinite(v) for v in all_cm):
            surface_cm_max = max(all_cm)
    fit, fit_omit, omit_meta, order, groups, joint, counts = [], [], {}, [], [], [], []
    control_entries = []
    for i, r in enumerate(rows):
        line = r.get("line", i)
        if type(line) != int:
            raise ValueError("Use integer line numbers")
        r_dir = r.get("reading_direction") or top_dir
        r_cm_max = r.get("cm_max", surface_cm_max if r_dir == top_dir else None)
        norm_slots = normalize_slots(r["slots"], reading_direction=r_dir, cm_max=r_cm_max)
        g, signs = row(norm_slots, line)
        n = len(signs)
        counts.append(n)
        m_slots = []
        if r.get("mirrored"):
            m_dir = r.get("mirrored_reading_direction") or r_dir
            m_cm_max = r.get("mirrored_cm_max", surface_cm_max if m_dir == top_dir else None)
            m_slots = normalize_slots(r["mirrored"], reading_direction=m_dir, cm_max=m_cm_max)
        if n >= 2:
            joint.append(g)
        if n >= 3:
            fit.append(dict(name=f"r{i}", slots=norm_slots, mirrored=m_slots))
        if a.omit_weakest and n >= 4:
            masked, meta = omit_weakest_slot(norm_slots)
            if masked is not None:
                fit_omit.append(dict(name=f"r{i}", slots=masked, mirrored=[]))
                omit_meta[f"r{i}"] = meta
        if a.controls:
            ck = _control_kind(r.get("control"))
            if ck is not None:
                control_entries.append(dict(
                    name=f"r{i}", kind=ck, line=line, informative_slots=n,
                    fit_name=f"r{i}" if n >= 3 else None, mirror_of=None,
                    group_name=f"r{i}" if n >= 4 else None,
                ))
        if n >= 4:
            order.append(signs)
            groups.append((f"r{i}", [g], n >= 8))
            if r.get("mirrored"):
                m, observed = row(m_slots, line)
                if len(observed) < 4:
                    raise ValueError("A mirror comparison needs four informative signs")
                groups.append((f"r{i}-mirror", [m], False))
                if a.controls:
                    control_entries.append(dict(
                        name=f"r{i}-mirror", kind="mirror", line=line, informative_slots=len(observed),
                        fit_name=None, mirror_of=f"r{i}", group_name=f"r{i}-mirror",
                    ))
    if a.controls and isinstance(data.get("controls"), dict):
        for raw_kind, ctrl_rows in data["controls"].items():
            ck = _control_kind(raw_kind)
            if ck is None:
                raise ValueError(f"Unsupported control kind: {raw_kind}")
            for j, cr in enumerate(ctrl_rows):
                cline = cr.get("line", j)
                if type(cline) != int:
                    raise ValueError("Use integer line numbers")
                c_dir = cr.get("reading_direction") or top_dir
                c_cm_max = cr.get("cm_max", surface_cm_max if c_dir == top_dir else None)
                c_slots = normalize_slots(cr["slots"], reading_direction=c_dir, cm_max=c_cm_max)
                cg, c_signs = row(c_slots, cline)
                cn = len(c_signs)
                cname = f"ctrl-{ck}-{j}"
                if cn >= 3:
                    fit.append(dict(name=cname, slots=c_slots, mirrored=[]))
                if cn >= 4:
                    groups.append((cname, [cg], False))
                control_entries.append(dict(
                    name=cname, kind=ck, line=cline, informative_slots=cn,
                    fit_name=cname if cn >= 3 else None, mirror_of=None,
                    group_name=cname if cn >= 4 else None,
                ))
    if len(joint) >= 2 and sum(counts) >= 6:
        groups.append(("joint", sorted(joint, key=lambda v: v[2]), sum(counts) >= 8))
    digest = hashlib.sha256(frozen).hexdigest()
    a.out.mkdir(mode=0o700)
    plan = dict(input_sha256=digest,
        counts=counts, fit=a.fit, order=a.order, parallels=bool(a.index), force_all=a.all,
        eligible_groups=[name for name, _, _ in groups])
    if a.omit_weakest:
        plan["omit_weakest"] = True
        plan["omit_weakest_slots"] = omit_meta
    if a.controls:
        plan["controls"] = True
    save(a.out / "plan.json", plan)
    if a.index and groups:
        index = prepare.load(a.index)
        for name, group, deep in groups:
            result = search(group, index, deep=1. if deep or a.all else .05)
            save(a.out / (name + ".json"), result)
    if a.fit and fit:
        ladder("fitrow", fit, a.out)
    if a.omit_weakest and fit_omit:
        ladder("fitrow", fit_omit, a.out, name="fitrow_omit_weakest")
    if a.order and order:
        ladder("fromshares", dict(name="local", size=1.1, rows=order), a.out)
    if a.controls:
        fit_path = a.out / "fitrow.out.json"
        fit_by_name = {}
        if fit_path.is_file():
            loaded_fit = json.loads(fit_path.read_text(encoding="utf-8"))
            if isinstance(loaded_fit, list):
                fit_by_name = {item["name"]: item for item in loaded_fit if isinstance(item, dict) and "name" in item}
        kinds = {k: dict(count=0, rows=[]) for k in CONTROL_KINDS}
        for entry in control_entries:
            rec = dict(name=entry["name"], line=entry["line"], informative_slots=entry["informative_slots"])
            if entry["fit_name"] in fit_by_name:
                item = fit_by_name[entry["fit_name"]]
                rec["fit_summary"] = {k: item[k] for k in ("fit_in_all", "greek_weight", "shuffled_as_good", "error") if k in item}
            elif entry["mirror_of"] in fit_by_name and fit_by_name[entry["mirror_of"]].get("mirrored"):
                rec["fit_summary"] = fit_by_name[entry["mirror_of"]]["mirrored"]
            if a.index and entry["group_name"]:
                gpath = a.out / (entry["group_name"] + ".json")
                if gpath.is_file():
                    gdata = json.loads(gpath.read_text(encoding="utf-8"))
                    rec["index_summary"] = {k: gdata.get(k) for k in ("papyri_chance_best", "papyri_chance_mean", "all_chance_best", "all_chance_mean")}
            kinds[entry["kind"]]["rows"].append(rec)
            kinds[entry["kind"]]["count"] += 1
        present = [k for k in CONTROL_KINDS if kinds[k]["count"] > 0]
        missing = [k for k in CONTROL_KINDS if kinds[k]["count"] == 0]
        save(a.out / "controls_summary.json", dict(
            input_sha256=digest,
            total_controls=len(control_entries),
            present_kinds=present,
            missing_kinds=missing,
            kinds=kinds,
        ))
    print("Completed", len(fit) if a.fit else 0, "fits,", len(order) if a.order else 0,
          "order rows,", len(groups) if a.index else 0, "passage searches")


if __name__ == "__main__":
    main()
