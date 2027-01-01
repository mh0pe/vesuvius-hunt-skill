#!/usr/bin/env python3
"""Find the step that lost each letter you already know.

python scripts/where_lost.py "$WORK/known.json" --job "$WORK/job.json" \\
    letter="$WORK/scores.json" ladder="$WORK/ladder.json"

known.json gives the letters, {"k1": "Ε"}. The job gives the first two steps:
`sheet` asks whether the place is on the papyrus of this surface, `map` whether
any stroke stands out there. Add later steps in their order as NAME=FILE, with
scores from letter_rule.py or {"k1": the letter named there, true, false or null}.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from check_job import require, unique_object, validate
from check_run import around, centre, ink, maps_at, read, support
from blind_pack import leading
from null_audit import write

HALF = 1.5  # mm around the centre, a letter about 3 mm high
WHOLE = 0.9  # least share of that square on papyrus
STROKE = 25 / 254  # least contrast at any depth, as in the scorer's own scaling


def first_steps(source, known):
    """Measure the sheet and the map at each place. A missing place is a lost one."""
    job, _ = validate(source)
    ok, half = support(source, job), math.ceil(HALF / job["mm"])
    places = {n: centre(job["signs"][n])[:2] for n in known if n in job["signs"]}
    sheet, drawn = dict.fromkeys(known, False), dict.fromkeys(places, False)
    for name, (x, y) in places.items():
        square = ok[around(y, half), around(x, half)]
        sheet[name] = bool(square.sum() >= WHOLE * (2 * half + 1) ** 2)
    for depth in job["depths"]:
        maps = maps_at(source, job, job["written"], depth)
        for name, (x, y) in places.items():
            strokes = np.percentile(ink(maps, x, y, half), 95)
            beside = np.median(ink(maps, x, y, 3 * half))
            drawn[name] |= bool(strokes - beside >= STROKE)
    return {"sheet": sheet, "map": drawn}


def verdict(result, letter):
    """Say whether a step kept the known letter. None means it could not be tested."""
    if isinstance(result, dict):
        passes = result["passes"] or result["status"] == "upright_only"
        same = result["written"]["letter"] == letter
        return None if result["provisional"] else bool(passes and same)
    if isinstance(result, str):
        return leading(result) == letter
    require(result in (True, False, None), "Use a letter, true, false or null.")
    return result


def reason(result):
    """Repeat what the step said instead of the letter."""
    if isinstance(result, dict):
        seen = result["written"]
        return f", read as {seen['letter']} with {seen['share']:.2f}, {result['status']}"
    return f", read as {result}" if isinstance(result, str) else ""


def trace(known, steps):
    """Follow each letter to the first step that loses it, and note who brings it back."""
    table, lost, back = [], {}, {}
    for step, results in steps.items():
        line = dict.fromkeys(("came", "kept", "lost", "not measured", "back"), 0)
        for name, letter in known.items():
            kept = verdict(results.get(name), leading(letter))
            if name in lost:
                if kept:
                    line["back"] += 1
                    back.setdefault(name, step)
                continue
            line["came"] += 1
            line["not measured" if kept is None else "kept" if kept else "lost"] += 1
            if kept is False:
                lost[name] = step + reason(results.get(name))
        table.append({"step": step, **line})
    return {"steps": table, "lost": lost, "back": back}


def show(known, report):
    for line in [dict(zip(report["steps"][0], report["steps"][0])), *report["steps"]]:
        name, *numbers = line.values()
        print(f"{name:<10}" + "".join(f"{v:>14}" for v in numbers))
    for name, step in report["lost"].items():
        late = report["back"].get(name)
        late = f". It is back at {late}" if late else ""
        print(f"{name} ({known[name]}) was lost at {step}{late}.")
    last = report["steps"][-1]
    print(f"{last['kept']} of {len(known)} known letters came through to {last['step']}.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("known", type=Path)
    parser.add_argument("steps", nargs="*", metavar="NAME=FILE")
    parser.add_argument("--job", type=Path, help="measure the sheet and map steps")
    parser.add_argument("--out", type=Path, help="save the table in a new private file")
    args = parser.parse_intermixed_args(argv)
    try:
        known = read(args.known)
        steps = first_steps(args.job, known) if args.job else {}
        later = unique_object([s.split("=", 1) for s in args.steps])
        steps.update((name, read(path)) for name, path in later.items())
        require(known and steps, "Give known letters and at least one step.")
        report = trace(known, steps)
        show(known, report)
        if args.out:
            write(args.out, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
