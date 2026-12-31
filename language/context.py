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


def row(slots, line):
    variants = [[]]
    observed = []
    x0 = prev = None
    for slot in slots:
        if "gap" in slot:
            gap = slot["gap"]
            if (not isinstance(gap, list) or len(gap) != 2 or any(type(k) != int for k in gap)
                    or not 0 <= gap[0] <= gap[1] <= 60):
                raise ValueError("Expected a gap range within 0 to 60")
            variants = [v + [None] * k for v in variants for k in sorted(set(gap))][:4]
            continue
        x = float(slot["x"])
        if not math.isfinite(x) or (prev is not None and x < prev):
            raise ValueError("Give positions in increasing reading order")
        if x0 is None:
            x0 = x
        prev = x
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


def ladder(script, data, out):
    source = out / (script + ".json")
    save(source, data)
    target = out / (script + ".out.json")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.setdefault("NUMBA_CACHE_DIR", str(out.resolve() / "numba-cache"))
    with (out / (script + ".log")).open("x") as log:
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
    a = parser.parse_args()
    if not (a.index or a.fit or a.order) or (a.all and not a.index):
        parser.error("Select --fit, --order or --index. The --all option requires --index.")
    frozen = a.rows.read_bytes()
    rows = json.loads(frozen)["rows"]
    if not rows:
        parser.error("No rows supplied")
    fit, order, groups, joint, counts = [], [], [], [], []
    for i, r in enumerate(rows):
        line = r.get("line", i)
        if type(line) != int:
            raise ValueError("Use integer line numbers")
        g, signs = row(r["slots"], line)
        n = len(signs)
        counts.append(n)
        if n >= 2:
            joint.append(g)
        if n >= 3:
            fit.append(dict(name=f"r{i}", slots=r["slots"], mirrored=r.get("mirrored") or []))
        if n >= 4:
            order.append(signs)
            groups.append((f"r{i}", [g], n >= 8))
            if r.get("mirrored"):
                m, observed = row(r["mirrored"], line)
                if len(observed) < 4:
                    raise ValueError("A mirror comparison needs four informative signs")
                groups.append((f"r{i}-mirror", [m], False))
    if len(joint) >= 2 and sum(counts) >= 6:
        groups.append(("joint", sorted(joint, key=lambda v: v[2]), sum(counts) >= 8))
    a.out.mkdir(mode=0o700)
    save(a.out / "plan.json", dict(input_sha256=hashlib.sha256(frozen).hexdigest(),
        counts=counts, fit=a.fit, order=a.order, parallels=bool(a.index), force_all=a.all,
        eligible_groups=[name for name, _, _ in groups]))
    if a.index and groups:
        index = prepare.load(a.index)
        for name, group, deep in groups:
            result = search(group, index, deep=1. if deep or a.all else .05)
            save(a.out / (name + ".json"), result)
    if a.fit and fit:
        ladder("fitrow", fit, a.out)
    if a.order and order:
        ladder("fromshares", dict(name="local", size=1.1, rows=order), a.out)
    print("Completed", len(fit) if a.fit else 0, "fits,", len(order) if a.order else 0,
          "order rows,", len(groups) if a.index else 0, "passage searches")


if __name__ == "__main__":
    main()
