#!/usr/bin/env python3
"""Draw the strokes a reader saw, compare two readers, and let a third one settle.

python scripts/readings.py draw "$WORK/reader-1.json" "$WORK/reader-1.svg" --picture view.png
python scripts/readings.py compare "$WORK/reader-1.json" "$WORK/reader-2.json" \\
    "$WORK/third" "$WORK/third-key.json"
python scripts/readings.py settle "$WORK/third-key.json" "$WORK/reader-3.json" "$WORK/table.json"

A reading lists the letters somebody saw on one picture, in its pixels:
{"reader": "A", "picture": "view.png", "size": [4000, 3000], "mm": 0.03, "letters": [
  {"name": "Α", "second": "Λ", "confidence": 0.7, "round": 1,
   "strokes": [[[412, 300, 14], [430, 342, 22], [447, 391, 16]]]}]}
Every point of a stroke is x, y and the width of the ink there. Leave "name" out
for a sign that has strokes but no name yet.
"""

import argparse
import math
from pathlib import Path
import random
import secrets
from xml.sax.saxutils import escape, quoteattr

from blind_pack import leading
from check_job import finite, require
from check_run import outside, read
from null_audit import write

COLD, WARM, HOT = (70, 120, 220), (240, 190, 60), (220, 50, 40)  # confidence 0, 0.5 and 1
QUESTION = """Look at each place in the picture, in the order of the numbers.

places.json gives the middle of each place in pixels. Say what stands there, not
what stands beside it. Describe the strokes first. Then give Greek capitals with
shares out of 100. Use "-" for no letter. Some places are easy, others are not.
Do not guess words. Look at nothing but the picture.

Save your answers as JSON:
{"reader": "your name", "answers": {"001": {"Β": 60, "Ρ": 10, "-": 30}, "002": "-"}}
"""


def reading(path):
    """Read one reader's letters and check every number."""
    data, name = read(path), Path(path).name
    size, mm = data.get("size"), data.get("mm")
    require(isinstance(size, list) and len(size) == 2, f"{name} needs the size of its picture.")
    require(all(finite(v) and v > 0 for v in (*size, mm)), f"{name} needs a size and mm above 0.")
    for i, letter in enumerate(data["letters"], 1):
        at, strokes = f"{name}, letter {i}", letter.get("strokes")
        sure, turn = letter.get("confidence"), letter.setdefault("round", 1)
        require(finite(sure) and 0 <= sure <= 1, f"{at}: give a confidence from 0 to 1.")
        require(type(turn) is int and turn > 0, f"{at}: count rounds from 1.")
        require(strokes and all(strokes), f"{at} has no strokes.")
        for x, y, width in (point for stroke in strokes for point in stroke):
            require(all(map(finite, (x, y, width))) and width > 0, f"{at} has a bad point.")
            require(0 <= x <= size[0] and 0 <= y <= size[1], f"{at} lies off the picture.")
        named = leading(letter["name"]) if letter.get("name") else None
        letter["name"] = None if named == "-" else named
    return data


def ribbon(stroke, steps=6):
    """Return the outline of a stroke that swells and thins, with round ends."""
    points = stroke[:1] + [b for a, b in zip(stroke, stroke[1:]) if a[:2] != b[:2]]
    turns = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(points, points[1:])] or [0.0]

    def beside(point, angle):
        x, y, width = point
        return x + width / 2 * math.cos(angle), y + width / 2 * math.sin(angle)

    def end(point, angle):
        return [beside(point, angle - math.pi * k / steps) for k in range(1, steps)]

    left, right = [], []
    for i, point in enumerate(points):
        one, two = turns[max(i - 1, 0)], turns[min(i, len(turns) - 1)]
        along = math.atan2(math.sin(one) + math.sin(two), math.cos(one) + math.cos(two))
        left.append(beside(point, along + math.pi / 2))
        right.append(beside(point, along - math.pi / 2))
    far = end(points[-1], turns[-1] + math.pi / 2)
    near = end(points[0], turns[0] - math.pi / 2)
    return left + far + right[::-1] + near


def colour(sure):
    """Blue is a guess, yellow is even, red is certain."""
    low, high, part = (COLD, WARM, 2 * sure) if sure < 0.5 else (WARM, HOT, 2 * sure - 1)
    return "#" + "".join(f"{round(a + (b - a) * part):02x}" for a, b in zip(low, high))


def draw(source, target, picture=None):
    """Write an SVG to lay over the picture. A dashed edge marks a later round."""
    data = reading(source)
    (w, h), mm = data["size"], data["mm"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" '
        f'width="{w * mm:g}mm" height="{h * mm:g}mm">'
    ]
    if picture:
        lines.append(f'<image href={quoteattr(picture)} width="{w:g}" height="{h:g}"/>')
    for letter in sorted(data["letters"], key=lambda q: q["confidence"]):
        name, sure, turn = letter["name"] or "?", letter["confidence"], letter["round"]
        other = f", or {letter['second']}" if letter.get("second") else ""
        edge = ' stroke-dasharray="6 4"' if turn > 1 else ""
        lines.append(
            f'<g data-letter="{name}" data-confidence="{sure:g}" data-round="{turn}" '
            f'fill="{colour(sure)}" fill-opacity="0.45" stroke="{colour(sure)}"{edge}>'
            f"<title>{escape(f'{name} {sure:.2f}{other}, round {turn}')}</title>"
        )
        for stroke in letter["strokes"]:
            shape = " ".join(f"{x:.1f},{y:.1f}" for x, y in ribbon(stroke))
            line = " ".join(f"{x:g},{y:g}" for x, y, _ in stroke)
            widths = " ".join(f"{width:g}" for *_, width in stroke)
            lines.append(f'<polygon points="{shape}"/>')
            lines.append(f'<polyline points="{line}" data-widths="{widths}" fill="none"/>')
        lines.append("</g>")
    with outside(target).open("x", encoding="utf-8") as stream:
        stream.write("\n".join([*lines, "</svg>\n"]))
    print(f"{len(data['letters'])} letters drawn.")


def middle(letter):
    """Return the middle of the box around all strokes."""
    xs, ys, _ = zip(*(point for stroke in letter["strokes"] for point in stroke))
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def places(one, two, reach):
    """Match the letters of two readers, nearest first and each once. Keep the rest."""
    a, b = [[(middle(q), q) for q in data["letters"]] for data in (one, two)]
    near = sorted(
        (math.dist(p[0], q[0]), i, j) for i, p in enumerate(a) for j, q in enumerate(b)
    )
    left, right, found = dict(enumerate(a)), dict(enumerate(b)), []
    for far, i, j in near:
        if far <= reach and i in left and j in right:
            (p, letter), (q, other) = left.pop(i), right.pop(j)
            found.append(([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], letter, other))
    found += [(list(at), letter, None) for at, letter in left.values()]
    found += [(list(at), None, letter) for at, letter in right.values()]
    return found


def compare(first, second, pack, key, reach=1.5, seed=None):
    """List what two readers agree on, and ask a third about the rest without names."""
    pack, key = outside(pack), outside(key)
    require(not key.is_relative_to(pack), "Keep the key outside the pack.")
    require(not key.exists() and not pack.exists(), "Use a new pack and a new key.")
    one, two = reading(first), reading(second)
    who = [data.get("reader") or Path(p).stem for data, p in ((one, first), (two, second))]
    require(who[0] != who[1], "Give the two readers different names.")
    require(
        (one["size"], one["mm"]) == (two["size"], two["mm"]),
        "The two readings belong to pictures of another size or scale.",
    )
    seed = secrets.randbits(32) if seed is None else seed
    rng, table = random.Random(seed), []
    for at, *letters in places(one, two, reach / one["mm"]):
        seen = {n: q and [q["name"], q["confidence"]] for n, q in zip(who, letters)}
        names = [q["name"] if q else None for q in letters]
        agreed = names[0] is not None and names[0] == names[1]
        table.append({"at": [round(v, 1) for v in at], "readers": seen, "agreed": agreed})
    rng.shuffle(table)
    open_, clear = [[p for p in table if p["agreed"] is state] for state in (False, True)]
    asked = open_ + clear[: len(open_)]  # letters both named show whether the third one reads
    rng.shuffle(asked)
    for i, place in enumerate(asked, 1):
        place["number"] = f"{i:03}"
    pack.mkdir(parents=True)
    (pack / "QUESTION.txt").write_text(QUESTION, encoding="utf-8")
    spots = {place["number"]: place["at"] for place in asked}
    write(pack / "places.json", {"picture": one.get("picture"), "places": spots})
    write(key, {"seed": seed, "readers": who, "mm": one["mm"], "places": table})
    print(
        f"{len(table)} places: {len(clear)} agreed, {len(open_)} open. The third reader "
        f"gets {len(asked)}, {len(asked) - len(open_)} of them agreed ones."
    )


def settle(key, answers, target):
    """A name needs two of three readers. Everything else stays in the table as open."""
    record, sheet = read(key), read(answers)
    third = sheet.get("reader") or Path(answers).stem
    require(third not in record["readers"], "The third reader has to be somebody else.")
    asked = {p["number"] for p in record["places"] if "number" in p}
    missing = asked ^ sheet["answers"].keys()
    require(not missing, f"{third} needs one answer for {', '.join(sorted(missing))}.")
    table, tested, named = [], 0, 0
    for place in record["places"]:
        names = {n: q and q[0] for n, q in place["readers"].items()}
        letter = next(iter(names.values())) if place["agreed"] else None
        state = "agreed" if place["agreed"] else "open"
        if "number" in place:
            said = leading(sheet["answers"][place["number"]])
            if place["agreed"]:
                tested, named = tested + 1, named + (said == letter)
            elif said not in (None, "-") and said in names.values():
                letter, state = said, "two of three"
            names[third] = said
        row = {"at": place["at"], "letter": letter, "state": state, "names": names}
        table.append(row | {"readers": place["readers"]})
    table.sort(key=lambda row: row["at"][::-1])
    write(target, {"mm": record["mm"], "places": table})
    states = [row["state"] for row in table]
    print(
        f"{len(table)} places: {states.count('agreed')} agreed, "
        f"{states.count('two of three')} settled by {third}, {states.count('open')} open. "
        "Open places stay in the table."
    )
    print(f"{third} named {named} of {tested} letters on which the first two agree.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("draw")
    step.add_argument("reading", type=Path)
    step.add_argument("target", type=Path)
    step.add_argument("--picture", help="picture under the strokes, as seen from the SVG")
    step = steps.add_parser("compare")
    for name in ("first", "second", "pack", "key"):
        step.add_argument(name, type=Path)
    step.add_argument("--reach", type=float, default=1.5, help="mm between two middles")
    step.add_argument("--seed", type=int)
    step = steps.add_parser("settle")
    for name in ("key", "answers", "target"):
        step.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.step == "draw":
            draw(args.reading, args.target, args.picture)
        elif args.step == "compare":
            compare(args.first, args.second, args.pack, args.key, args.reach, args.seed)
        else:
            settle(args.key, args.answers, args.target)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
