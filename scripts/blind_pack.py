#!/usr/bin/env python3
"""Make numbered pictures for a fresh AI reader, and score the answers.

python scripts/blind_pack.py make "$WORK/job.json" "$WORK/pack" "$WORK/key.json" \\
    --letters "$WORK/letters.json"
python scripts/blind_pack.py score "$WORK/key.json" "$WORK/reader-1.json" "$WORK/reader-2.json"

letters.json names signs of the job: {"proposed": {"p1": "Β"}, "known": {"k1": "Ε"}}.
Every picture has the same size, scale and gray levels. The key stays with you
until all answers are in.
"""

import argparse
import hashlib
from itertools import combinations
import math
from pathlib import Path
import random
import secrets

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from check_job import finite, require, validate
from check_run import centre, maps_at, outside, read, support
from null_audit import ONE_WAY, chance, shifted, write

GREEK = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
TWINS = str.maketrans("ABEZHIKMNOPTYXCϹ", "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧΣΣ")  # Latin and lunate forms
WIDE, FINE = 12.0, 0.03  # mm across each picture, mm per picture pixel
QUESTION = """Look at each picture on its own, in the order of the numbers.

Dark is possible ink, blue is missing papyrus, the bar is 5 mm long. Four marks
show the middle. Answer for the sign that stands there, not for its neighbours.
Some pictures show no writing, the other face of the sheet or a mirrored view.

Describe the strokes first, where they stand and what is missing. Then give
Greek capitals with shares out of 100. Use "-" for no letter in the middle, also
for one that only reads in a mirror. Do not guess words. Look at nothing but
these pictures, and do not change an answer afterwards.

Save your answers as JSON:
{"pack": "PACK", "reader": "your name", "answers": {"001": {"Β": 60, "Ρ": 10, "-": 30}, "002": "-"}}
"""


def view(maps, place, mm, flip, turn):
    """Cut one picture the way letter_rule.py cuts its crops, dark strokes on light."""
    x, y, slope = place
    g = (np.arange(round(WIDE / FINE)) + 0.5) * FINE - WIDE / 2
    u, v = np.meshgrid(-g if flip else g, g)
    t = math.radians(slope + (180 if turn else 0))
    at = [
        y + (u * math.sin(t) + v * math.cos(t)) / mm,
        x + (u * math.cos(t) - v * math.sin(t)) / mm,
    ]
    shares = [(map_coordinates(m, at, output="f4", order=1) - 1) / 254 for m in maps]
    bare = np.any([map_coordinates(m, at, order=0) == 0 for m in maps], 0)
    gray = 255 * (1 - np.clip(np.mean(shares, 0), 0, 1))
    picture = np.repeat(gray.round().astype(np.uint8)[..., None], 3, 2)
    picture[bare] = 255, 210, 160
    n, edge = len(g), 24
    page = np.full((n + 2 * edge, n + 2 * edge, 3), 255, np.uint8)
    page[edge:-edge, edge:-edge] = picture
    middle = slice(edge + n // 2 - 2, edge + n // 2 + 2)
    for end in (slice(6, edge - 4), slice(4 - edge, -6)):
        page[end, middle] = page[middle, end] = 0
    page[-14:-9, edge : edge + round(5 / FINE)] = 0
    return page


def make(source, pack, key, letters, seed=None):
    """Mix candidates, known letters and at least as many controls as candidates."""
    pack, key = outside(pack), outside(key)
    require(not key.is_relative_to(pack), "Keep the key outside the pack.")
    require(not key.exists() and not pack.exists(), "Use a new pack and a new key.")
    job, _ = validate(source)
    proposed, known = letters.get("proposed", {}), letters.get("known", {})
    strange = (proposed.keys() | known.keys()) - job["signs"].keys()
    require(not strange, f"Not in the job: {', '.join(sorted(strange))}.")
    signs = {k: v for k, v in job["signs"].items() if k not in known}
    require(signs, "The job has no candidates besides the known letters.")
    written, back, flip = job["written"], job["back"], job["mirror"]
    items = [("candidate", k, v, written, flip) for k, v in signs.items()]
    items += [("known", k, job["signs"][k], written, flip) for k in known]
    items += [("back", k, v, back, not flip) for k, v in signs.items()]
    items += [
        ("mirror", k, v, written, not flip)
        for k, v in signs.items()
        if proposed.get(k) and leading(proposed[k]) in ONE_WAY
    ]
    seed = secrets.randbits(32) if seed is None else seed
    beside = shifted(job, support(source, job), 1, seed)
    items += [
        ("shifted", k, v, written, flip)
        for k, v in beside.items()
        if k.removesuffix(" shifted 1") in signs
    ]
    random.Random(seed).shuffle(items)
    maps = {face: maps_at(source, job, face) for face in (written, back)}
    pack.mkdir(parents=True)
    entries = {}
    for i, (kind, name, sign, face, mirrored) in enumerate(items, 1):
        picture = view(maps[face], centre(sign), job["mm"], mirrored, job["turn"])
        path = pack / f"{i:03}.png"
        cv2.imwrite(str(path), picture)
        letter = proposed.get(name) if kind == "candidate" else known.get(name)
        entries[path.stem] = {"kind": kind, "sign": name, "letter": letter}
        entries[path.stem]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    number = hashlib.sha256("".join(e["sha256"] for e in entries.values()).encode())
    number = number.hexdigest()[:12]
    (pack / "QUESTION.txt").write_text(QUESTION.replace("PACK", number), encoding="utf-8")
    write(key, {"pack": number, "seed": seed, "items": entries})
    print(f"Pack {number}: {len(items)} pictures, {len(signs)} of them candidates.")


def leading(answer):
    """Return a Greek capital, "-" for no letter, or None if nothing leads with half."""
    shares = {}
    for name, share in ({answer: 100} if isinstance(answer, str) else answer).items():
        name = name.strip().upper().translate(TWINS)
        require(name == "-" or (len(name) == 1 and name in GREEK), f"{name!r} is no answer.")
        require(finite(share) and share >= 0, "Give shares from 0 to 100.")
        shares[name] = shares.get(name, 0) + share
    first, second, *_ = [*sorted(shares.values(), reverse=True), 0, 0]
    clear = first > second and 2 * first >= sum(shares.values())
    return max(shares, key=shares.get) if clear else None


def score(key, answers):
    """Count right letters, letters read into controls, and agreement."""
    items, readers = key["items"], {}
    for path in answers:
        sheet = read(path)
        name = f"{sheet.get('reader', 'reader')} ({Path(path).name})"
        require(sheet["pack"] == key["pack"], f"{name} answered another pack.")
        missing = items.keys() ^ sheet["answers"].keys()
        require(not missing, f"{name} needs one answer for {', '.join(sorted(missing))}.")
        readers[name] = {n: leading(a) for n, a in sheet["answers"].items()}
    kinds = {}
    for n, item in items.items():
        kinds.setdefault(item["kind"], []).append(n)
    controls = [n for k in ("back", "mirror", "shifted") for n in kinds.get(k, [])]
    candidates, known = kinds["candidate"], kinds.get("known", [])
    report = {"readers": {}, "agreement": {}}
    for name, said in readers.items():
        letter = {n: said[n] not in (None, "-") for n in items}
        right = {n: said[n] == leading(items[n]["letter"] or "-") for n in items}
        asked = [n for n in candidates if items[n]["letter"]]
        a, b = sum(letter[n] for n in candidates), sum(letter[n] for n in controls)
        report["readers"][name] = {
            "known letters right": [sum(right[n] for n in known), len(known)],
            "proposed letters named": [sum(right[n] for n in asked), len(asked)],
            "any letter on candidates": [a, len(candidates)],
            "false letters on controls": [b, len(controls)],
            "chance": round(chance(a, len(candidates), b, len(controls)), 4),
        }
    for one, two in combinations(readers, 2):
        report["agreement"][f"{one} and {two}"] = {
            kind: [sum(readers[one][n] == readers[two][n] for n in part), len(part)]
            for kind, part in (("candidates", candidates), ("controls", controls))
        }
    return report


def show(report):
    for name, r in report["readers"].items():
        print(f"{name}:")
        for what, value in r.items():
            if what != "chance":
                print(f"  {what}: {value[0]} of {value[1]}")
        more = "clearly more" if r["chance"] <= 0.05 else "NOT clearly more"
        print(f"  {more} letters on candidates than on controls (chance {r['chance']:g})")
    for pair, r in report["agreement"].items():
        same = ", ".join(f"{a} of {b} {kind}" for kind, (a, b) in r.items())
        print(f"{pair} give the same answer on {same}.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("make")
    for name in ("job", "pack", "key"):
        step.add_argument(name, type=Path)
    step.add_argument("--letters", type=Path, required=True)
    step.add_argument("--seed", type=int, help="repeat an earlier pack")
    step = steps.add_parser("score")
    step.add_argument("key", type=Path)
    step.add_argument("answers", nargs="+", type=Path)
    step.add_argument("--out", type=Path, help="save the counts in a new private file")
    args = parser.parse_args(argv)
    try:
        if args.step == "make":
            make(args.job, args.pack, args.key, read(args.letters), args.seed)
        else:
            report = score(read(args.key), args.answers)
            show(report)
            if args.out:
                write(args.out, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
