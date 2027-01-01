#!/usr/bin/env python3
"""Count how often the letter test passes where there is nothing to read.

python scripts/null_audit.py make "$WORK/job.json" "$WORK/null"
    writes mirror.json, back.json and shifted.json. Score each of them with
    letter_rule.py as you scored the front.
python scripts/null_audit.py rows "$WORK/rows.json" "$WORK/null-rows.json"
    writes the same rows with their letters shuffled, for the word and row tests.
python scripts/null_audit.py count "$WORK/scores.json" mirror="$WORK/mirror.json" ...
    compares the front with any number of controls. It reads scores from
    letter_rule.py, or {"name": true, false or null} from any other test.
    --average counts only letters that hold on the average of all placements.
"""

import argparse
import json
import math
import os
from pathlib import Path
import random

import cv2
import numpy as np
from scipy.stats import binomtest, fisher_exact

from check_job import require, unique_object, validate
from check_run import centre, outside, read, support

ONE_WAY = set("ΒΓΕΖΚΝΞΡΣ")  # the other capitals look the same in a mirror
# B2 still named a drawn letter from 2.5 mm beside it in 13 of 48 tries, from 3.5 mm in 1.
CLEAR, FAR = 3.5, 10.0  # mm from the named places
HALF = 4.3  # mm of papyrus around a place, half of the scorer's largest view


def write(path, data):
    with outside(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=1)


def shifted(job, ok, each=1, seed=1):
    """Draw places on papyrus, beside the named ones but on none of them."""
    rng, mm = random.Random(seed), job["mm"]
    square = np.ones([2 * math.ceil(HALF / mm) + 1] * 2, np.uint8)
    edge = dict(borderType=cv2.BORDER_CONSTANT, borderValue=0)
    free, drawn = cv2.erode(ok.astype(np.uint8), square, **edge), {}

    def take(x, y):
        cv2.circle(free, (round(x), round(y)), math.ceil(CLEAR / mm) + 1, 0, -1)

    for sign in job["signs"].values():
        take(*centre(sign)[:2])
    for name, sign in job["signs"].items():
        x, y, slope = centre(sign)
        for k in range(1, each + 1):
            for _ in range(500):
                turn, far = rng.uniform(0, math.tau), rng.uniform(CLEAR, FAR) / mm
                u, v = round(x + far * math.cos(turn)), round(y + far * math.sin(turn))
                if 0 <= u < free.shape[1] and 0 <= v < free.shape[0] and free[v, u]:
                    drawn[f"{name} shifted {k}"] = [u, v, slope]
                    take(u, v)
                    break
    return drawn


def make(source, folder, each=1, seed=1):
    """Write control jobs that go through the same scorer with the same rule."""
    source, folder = Path(source).absolute(), outside(folder)
    job, _ = validate(source)
    places = shifted(job, support(source, job), each, seed)
    way = os.path.relpath(source.parent.resolve(), folder.resolve())
    job["maps"] = {k: os.path.join(way, v) for k, v in job["maps"].items()}
    job.pop("known", None)
    front, back, mirror = job["written"], job["back"], job["mirror"]
    jobs = {
        "mirror": dict(job, mirror=not mirror),
        "back": dict(job, written=back, back=front, mirror=not mirror),
        "shifted": dict(job, signs=places),
    }
    folder.mkdir(parents=True)
    for name, control in jobs.items():
        if control["signs"]:
            write(folder / f"{name}.json", dict(control, control=name))
        asked = len(job["signs"]) * (each if name == "shifted" else 1)
        print(f"{name}: {len(control['signs'])} of {asked} places")


def shuffle(slots, rng):
    """Move the letters of a row to other places. Positions and gaps stay."""
    spots = [i for i, slot in enumerate(slots) if "gap" not in slot]
    new, order = list(slots), spots[:]
    while len(spots) > 1 and order == spots:
        rng.shuffle(order)
    for i, j in zip(spots, order):
        new[i] = {**slots[j], "x": slots[i]["x"]}
    return new


def rows(source, target, times=20, seed=1):
    """Write every row `times` times with its letters in another order."""
    rng, out = random.Random(seed), []
    for row in read(source)["rows"]:
        for _ in range(times):
            new = {"line": len(out) + 1, "slots": shuffle(row["slots"], rng)}
            if row.get("mirrored"):
                new["mirrored"] = shuffle(row["mirrored"], rng)
            out.append(new)
    write(target, {"rows": out})
    print(f"{len(out)} shuffled rows, {times} for each row in order")


def load(path, without=(), average=False):
    """Return the letters that passed, usable and all tries, and the settings."""
    passed, usable, settings = [], 0, set()
    results = [r for name, r in read(path).items() if name not in without]
    for result in results:
        letter, verdict = None, result
        ready = not average or (isinstance(result, dict) and "holds_on_average" in result)
        require(ready, f"{Path(path).name} has no averages. Score it with letter_rule.py again.")
        if isinstance(result, dict):
            settings.add((result["fold"], *result["reader_order"], *result["depths"]))
            letter = result["written"]["letter"]
            verdict = result["holds_on_average" if average else "passes"]
            verdict = None if result["provisional"] else verdict
        require(verdict in (True, False, None), "Use true, false or null for each name.")
        usable += verdict is not None
        if verdict:
            passed.append(letter)
    require(usable, f"{Path(path).name} has no usable result. Check --scroll and support.")
    return passed, usable, len(results), settings


def chance(ours, n, theirs, m):
    """One-sided exact test. How easily would equal rates give this much more?"""
    table = [[ours, n - ours], [theirs, m - theirs]]
    return float(fisher_exact(table, alternative="greater")[1])


def count(front, controls, without=(), average=False):
    """Compare the front with each control under the same rule and settings."""
    require("front" not in controls, "Name a control mirror, back, shifted or anything but front.")
    sets = {name: load(path, average=average) for name, path in controls.items()}
    sets = {"front": load(front, without, average), **sets}
    settings = {frozenset(s[3]) for s in sets.values()}
    require(
        len(settings) == 1 and len(*settings) <= 1,
        "Front and controls were scored with different folds, readers or depths.",
    )
    report = {}
    for name, (passed, usable, tried, scored) in sets.items():
        found = {"passed": len(passed), "one_way": sum(c in ONE_WAY for c in passed)}
        # Α reads as Α in a mirror as well, so a mirror only counts one-way letters.
        key = "one_way" if name == "mirror" and scored else "passed"
        low, high = binomtest(found[key], usable).proportion_ci(0.95, "exact")
        report[name] = line = {"tried": tried, "usable": usable, **found, "counted": key}
        line["share"] = [round(float(v), 3) for v in (found[key] / usable, low, high)]
        if name == "front":
            continue
        ours, n = report["front"][key], report["front"]["usable"]
        line["on_front"] = [round(v * n, 1) for v in line["share"][::2]]
        line["chance"] = round(chance(ours, n, found[key], usable), 4)
        line["front_has"] = "no more"
        if line["chance"] <= 0.05:
            line["front_has"] = "clearly more"
        elif report["front"]["passed"] and chance(ours, n, 0, usable) > 0.05:
            line["front_has"] = "too few to tell"
    return report


def show(report):
    """Print all counts, then what noise alone would give on the front."""
    for name, r in report.items():
        share, low, high = r["share"]
        which = "One-way share" if r["counted"] == "one_way" else "Share"
        print(
            f"{name}: {r['passed']} of {r['usable']} pass, {r['one_way']} with a one-way "
            f"letter, {r['tried'] - r['usable']} unusable. "
            f"{which} {share:.0%} ({low:.0%} to {high:.0%})."
        )
    controls, verdicts = list(report.items())[1:], {}
    for name, r in controls:
        what = "one-way letters" if r["counted"] == "one_way" else "passes"
        mean, most = r["on_front"]
        print(
            f"Noise as in {name} gives {mean:g} {what} on the front, at most {most:g}. "
            f"The front has {r['front_has']} (chance {r['chance']:g})."
        )
        verdicts.setdefault(r["front_has"], []).append(name)
    if "no more" in verdicts:
        print(f"Do not report these letters. Noise does as well: {', '.join(verdicts['no more'])}.")
    elif "too few to tell" in verdicts:
        print(f"Still open. Too few letters for: {', '.join(verdicts['too few to tell'])}.")
    else:
        print("The front stands out from every control.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("make")
    step.add_argument("job", type=Path)
    step.add_argument("folder", type=Path)
    step.add_argument("--each", type=int, default=1, help="shifted places for each sign")
    step = steps.add_parser("rows")
    step.add_argument("rows", type=Path)
    step.add_argument("target", type=Path)
    step.add_argument("--times", type=int, default=20, help="shuffles for each row")
    for name in ("make", "rows"):
        steps.choices[name].add_argument("--seed", type=int, default=1)
    step = steps.add_parser("count")
    step.add_argument("front", type=Path)
    step.add_argument("controls", nargs="+", metavar="NAME=FILE")
    step.add_argument("--without", type=Path, help="known.json, names the front leaves out")
    step.add_argument("--average", action="store_true", help="count letters that hold on average")
    step.add_argument("--out", type=Path, help="save the counts in a new private file")
    args = parser.parse_args(argv)
    try:
        if args.step == "make":
            make(args.job, args.folder, args.each, args.seed)
        elif args.step == "rows":
            rows(args.rows, args.target, args.times, args.seed)
        else:
            known = read(args.without) if args.without else ()
            controls = unique_object([c.split("=", 1) for c in args.controls])
            report = count(args.front, controls, known, args.average)
            if args.average:
                print("Counted are letters that hold on the average of all placements.")
            show(report)
            if args.out:
                write(args.out, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
