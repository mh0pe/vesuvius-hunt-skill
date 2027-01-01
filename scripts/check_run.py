#!/usr/bin/env python3
"""Check a big run before it starts, and prove afterwards that nothing is left running.

python scripts/check_run.py before "$WORK/run.json"
python scripts/check_run.py list "$WORK/run.json" -- YOUR PROVIDER'S LISTING COMMAND
python scripts/check_run.py after "$WORK/run.json"

Copy examples/run.json and read references/run-guards.md. Every job has to pass
check_job.py first. No model is loaded, and only the command you give to `list`
can contact a service.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from check_job import check_signs, finite, require, scroll_key, unique_object, validate

ROOT = Path(__file__).resolve().parents[1]
INK = 0.5  # mean of the readers at depth zero, the protocol's cutoff for shapes


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def outside(path):
    """Keep runs, packs and keys out of this public checkout."""
    path = Path(path).absolute()
    require(not path.resolve().is_relative_to(ROOT), "Use a folder outside this checkout.")
    return path


def centre(sign):
    """Return x, y and slope of a point or box, as letter_rule.py reads them."""
    if len(sign) == 4:
        return (sign[0] + sign[2]) / 2, (sign[1] + sign[3]) / 2, 0.0
    return sign[0], sign[1], sign[2] if len(sign) == 3 else 0.0


def plain(path):
    """Resolve the folders of a path and keep the file's own name."""
    return Path(path).absolute().parent.resolve() / Path(path).name


def files(source, job):
    """List face, depth and path of every map the job reads."""
    folder = Path(source).absolute().parent
    return [
        (face, depth, plain(folder / template.format(face=face, d=depth)))
        for template in job["maps"].values()
        for face in (job["written"], job["back"])
        for depth in job["depths"]
    ]


def pixels(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    require(
        image is not None and image.ndim == 2 and image.dtype == np.uint8,
        f"Cannot decode {Path(path).name}.",
    )
    return image


def support(source, job):
    """Mark the pixels that every map covers, one map in memory at a time."""
    common = True
    for *_, path in files(source, job):
        common = common & (pixels(path) > 0)
    return common


def maps_at(source, job, face, depth="+0"):
    """Load one map per reader for a face and a depth."""
    return [pixels(p) for f, d, p in files(source, job) if (f, d) == (face, depth)]


def around(v, half):
    """Select the stored pixels within `half` of a row or column."""
    return slice(max(round(v) - half, 0), round(v) + half + 1)


def ink(maps, x, y, half):
    """Return the readers' mean ink shares in a square around a stored pixel."""
    squares = [np.maximum(m[around(y, half), around(x, half)], 1) for m in maps]
    return (np.mean(squares, 0) - 1) / 254


def sums(path):
    """Read a list as sha256sum writes it. Names are relative to the list."""
    path, listed = Path(path), {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        require(entry, f"{path.name} needs lines as sha256sum writes them.")
        listed[plain(path.parent / entry[2])] = entry[1]
    require(listed, f"{path.name} lists no file.")
    return listed


def compare(path, sha):
    """Say what is wrong with a local copy, or return None."""
    if not path.is_file():
        return f"{path.name} is missing"
    with path.open("rb") as stream:
        same = hashlib.file_digest(stream, "sha256").hexdigest() == sha
    return None if same else f"{path.name} differs from the listed original"


def number(record, key, least=0):
    value = record[key]
    require(finite(value) and value >= least, f"Give {key} as a number from {least}.")
    return value


def identity(path, job, listed):
    """Check that a map is the one its maker listed, from the sheet you mean."""
    parts = path.stem.split("__")
    if len(parts) == 5:
        named = scroll_key(parts[0]), parts[1]
        if named != (scroll_key(job["scroll"]), job["sheet"]):
            return f"{path.name} names another scroll or sheet"
    if path not in listed:
        return f"{path.name} is not in the maker's list"
    return compare(path, listed[path])


def coverage(source, job, size, ok, least):
    """Check the places, the wanted areas and the spots known by eye."""
    problems, mm = [], job["mm"]
    known = {kind: job.get("known", {}).get(kind, {}) for kind in ("ink", "bare")}
    spots = list(job["signs"].items())
    for group in filter(None, known.values()):
        check_signs(group, *size)
        spots += group.items()
    off = [n for n, v in spots if not ok[int(centre(v)[1]), int(centre(v)[0])]]
    if off:
        problems.append(f"{len(off)} of {len(spots)} places lie off the papyrus, such as {off[0]}")
    if "control" in job:
        return problems
    wanted = job.get("wanted") or {}
    boxes = [len(box) == 4 for box in wanted.values()]
    require(boxes and all(boxes), "Name the wanted areas and give each as a box.")
    check_signs(wanted, *size)
    for name, (x0, y0, x1, y1) in wanted.items():
        part = ok[int(y0) : int(np.ceil(y1)), int(x0) : int(np.ceil(x1))]
        area = (x1 - x0) * (y1 - y0) * mm * mm / 100
        text = f"{name}: {part.mean():.0%} of {area:.1f} cm² is on every map"
        print(text)
        if part.mean() < least:
            problems.append(text)
    maps, half = maps_at(source, job, job["written"]), max(round(0.2 / mm), 1)
    for kind, group in known.items():
        for name, spot in group.items():
            value = ink(maps, *centre(spot)[:2], half).mean()
            if (value >= INK) != (kind == "ink"):
                problems.append(
                    f"{name} should be {kind} but has {value:.2f}. Check frame, flip and shift"
                )
    if not known["ink"]:
        print("No known ink given. A wrong frame, flip or shift would not show.")
    return problems


def estimate(run, places):
    """Scale the timed pilot to all places. Return hours, dollars and what fits."""
    each = number(run["pilot"], "minutes") / number(run["pilot"], "places", 1)
    require(each > 0, "Time a pilot first.")
    machines = number(run, "machines", 1)
    price = machines * number(run, "dollars_per_hour")
    start, hours = number(run, "start_minutes"), number(run["limit"], "hours")
    dollars = number(run["limit"], "dollars")
    if price:
        hours = min(hours, dollars / price)
    fits = int(max(hours * 60 - start, 0) * machines / each + 1e-9)
    needed = (start + each * places / machines) / 60
    return needed, needed * price, fits


def before(source):
    """Refuse wrong maps, missing papyrus and a cost above the limit."""
    source = Path(source).absolute()
    run, problems, places = read(source), [], 0
    require(run["jobs"], "List the jobs.")
    listed, least = sums(source.parent / run["sums"]), number(run, "least_cover")
    seen, grid = set(), {}
    for name in run["jobs"]:
        path = source.parent / name
        try:
            job, size = validate(path)
            places += len(job["signs"])
            maps = {item[-1] for item in files(path, job)}
            require(job.get("scroll") and job.get("sheet"), "Name scroll and sheet.")
            wrong = [identity(m, job, listed) for m in sorted(maps - seen)]
            seen |= maps
            if grid.get("maps") != maps:
                grid = {"maps": maps, "ok": support(path, job)}
            wrong += coverage(path, job, size, grid["ok"], least)
        except (OSError, ValueError) as exc:
            wrong = [exc]
        problems += [f"{name}: {text}" for text in wrong if text]
    hours, dollars, fits = estimate(run, places)
    cost = (
        f"{places} places need about {hours:.2g} h and ${dollars:.2f}. "
        f"The limit of {run['limit']['hours']} h and ${run['limit']['dollars']} "
        f"is enough for {fits}."
    )
    if fits < places:
        problems.append(cost)
    require(not problems, "Do not start.\n" + "\n".join(problems))
    print(cost)
    if dollars:
        print(
            "First set a stop that works without you: the provider's time limit, or "
            f"on the machine sudo shutdown -h +{round(run['limit']['hours'] * 60)}"
        )
    print(f"Ready. {len(run['jobs'])} jobs on {len(seen)} maps.")


def shows(name, entry):
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", entry["text"]) is not None


def listing(source, command):
    """Run the provider's own listing and keep its answer with the time."""
    book = outside(source).with_suffix(".machines.json")
    require(command, "Give the listing command after --.")
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    entry = {
        "at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "exit": done.returncode,
        "text": done.stdout + done.stderr,
    }
    entries = [*read(book), entry] if book.exists() else [entry]
    book.write_text(json.dumps(entries, indent=1), encoding="utf-8")
    ours = [name for name in read(source)["rented"] if shows(name, entry)]
    print(f"Exit {done.returncode}. Shows {', '.join(ours) or 'none of ours'}.")


def gone(name, entries, arrived):
    """A thing is gone if the command that once showed it no longer does."""
    showed = [e["command"] for e in entries if not e["exit"] and shows(name, e)]
    if not showed:
        return [f"{name} was in no listing while it ran, so its absence proves nothing"]
    wrong = []
    for command in showed:
        last = [e for e in entries if e["command"] == command][-1]
        if last["exit"]:
            wrong.append(f"the last listing for {name} failed")
        elif shows(name, last):
            wrong.append(f"{name} was still there at {last['at']}")
        elif datetime.fromisoformat(last["at"]).timestamp() < arrived:
            wrong.append(f"list again: {name} was last checked before the results came")
    return wrong


def after(source):
    """Accept the end only with results home and every rented thing gone."""
    source = Path(source).absolute()
    run, book = read(source), source.with_suffix(".machines.json")
    results = sums(source.parent / run["results"])
    problems = [compare(path, sha) for path, sha in results.items()]
    arrived = max([p.stat().st_mtime for p in results if p.is_file()], default=0)
    entries = read(book) if book.exists() else []
    if number(run, "dollars_per_hour") and len(run["rented"]) < run["machines"]:
        problems.append("name every rented machine and disk under rented")
    for name in run["rented"]:
        problems += gone(name, entries, arrived)
    for key in ("hours", "dollars"):
        if number(run["spent"], key) > run["limit"][key]:
            problems.append(f"{run['spent'][key]} {key} spent of {run['limit'][key]}")
    problems = list(dict.fromkeys(filter(None, problems)))
    require(not problems, "Not finished.\n" + "\n".join(problems))
    print(f"{len(results)} results are home. Gone: {', '.join(run['rented']) or 'none'}.")
    print(f"Spent {run['spent']['hours']} h and ${run['spent']['dollars']}.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("before", "list", "after"))
    parser.add_argument("run", type=Path, help="private JSON record of the run")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="for list, after --")
    args = parser.parse_args(argv)
    try:
        if args.step == "list":
            listing(args.run, args.command[args.command[:1] == ["--"] :])
        else:
            {"before": before, "after": after}[args.step](args.run)
    except KeyError as exc:
        parser.exit(1, f"The run record lacks {exc}.\n")
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
