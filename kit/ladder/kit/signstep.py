"""Screen possible paragraph bars on two registered readers and both faces.

python kit/ladder/kit/signstep.py items.json output_folder [minimum_score]

Each item supplies key, v3w, v5w, v3b, v5b, mm, mirror and optionally mask.
Use aligned 8-bit grayscale PNGs. Paths are relative to the working directory.
Each output uses stored pixel coordinates. Both rotations are tested.
Counts require the numerical thresholds and a supported opposite face.
Inspect every lead visually. Absence of a hit cannot exclude a scribal sign.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from signs import find

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from check_job import png_size, unique_object


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected a readable 8-bit grayscale image.")
    return image


def side(a, b, oa, ob, mm, mir, keep, mask):
    if any(v is None for v in (a, b, oa, ob)):
        raise ValueError("Both readers and both registered faces are required.")
    if any(v.shape != a.shape for v in (b, oa, ob) if v is not None):
        raise ValueError("Register all images on one grid before screening.")
    q = (a.astype("f4") + b) / 2
    opposite = (oa.astype("f4") + ob) / 2
    ok = (a > 0) & (b > 0)
    if mask is not None:
        if mask.shape != a.shape:
            raise ValueError("The mask must use the same grid as the images.")
        ok &= mask > 0
    height, width = q.shape
    out = []
    for turned in (False, True):

        def orient(image):
            image = image[:, ::-1] if mir else image
            return np.ascontiguousarray(image[::-1, ::-1] if turned else image)

        for h in find(orient(q), orient(ok), mm, 0.05):
            if h["kind"] != "paragraph line" or h["score"] < keep:
                continue
            x0, x1, y0, y1 = h["x0"], h["x1"], h["y0"], h["y1"]
            if turned:
                x0, x1, y0, y1 = width - x1, width - x0, height - y1, height - y0
            if mir:
                x0, x1 = width - x1, width - x0
            s = np.s_[max(0, int(y0)) : int(y1) + 1, max(0, int(x0)) : int(x1) + 1]
            marked = (q[s] > 90) & ok[s]
            values = [
                float(((z[s][marked].astype(float) - 1) / 254).mean())
                if marked.any()
                else 0.0
                for z in (a, b)
            ]
            supported = bool(
                marked.any() and ((oa[s][marked] > 0) & (ob[s][marked] > 0)).all()
            )
            overlap = float((opposite[s][marked] > 90).mean()) if supported else None
            veto = supported and overlap > 0.25
            counts = bool(
                supported and not veto and h["score"] >= 0.4 and min(values) >= 0.35
            )
            status = (
                "provisional"
                if not supported
                else "vetoed"
                if veto
                else "numerical_pass"
                if counts
                else "open"
            )
            out.append(
                dict(
                    x0=round(x0),
                    x1=round(x1),
                    y0=round(y0),
                    y1=round(y1),
                    length_mm=round(float(h["len"]), 2),
                    thickness_mm=round(float(h["thick"]), 2),
                    score=round(float(h["score"]), 3),
                    turned=turned,
                    v3=round(values[0], 2),
                    v5=round(values[1], 2),
                    on_other_face=None if overlap is None else round(overlap, 2),
                    counts=counts,
                    status=status,
                    provisional=not supported,
                    veto=veto,
                )
            )
    return out


def main(source, output, minimum):
    if not 0 <= minimum <= 1:
        raise ValueError("Minimum score must be between 0 and 1.")
    items = json.loads(
        source.read_text(encoding="utf-8"), object_pairs_hook=unique_object
    )
    if not isinstance(items, list) or not items:
        raise ValueError("Supply a nonempty JSON list of items.")
    output.mkdir(parents=True, exist_ok=True)
    for item in items:
        key = item["key"]
        if not key or Path(key).name != key or key in (".", ".."):
            raise ValueError("Use a plain filename stem as the item key.")
        mm, mirror = float(item["mm"]), item["mirror"]
        if not math.isfinite(mm) or mm <= 0 or type(mirror) is not bool:
            raise ValueError("Supply positive mm per pixel and a Boolean mirror value.")
        seen = set()
        maps = []
        for tag in ("v3w", "v5w", "v3b", "v5b"):
            if not item.get(tag):
                raise ValueError(f"Missing {tag}. Both readers and faces are required.")
            path = Path(item[tag])
            png_size(path, tag, seen)
            maps.append(load(path))
        mask = load(item["mask"]) if item.get("mask") else None
        rows = []
        for face, images, flip in (
            ("written", maps, mirror),
            ("back", maps[2:] + maps[:2], not mirror),
        ):
            rows.extend(
                dict(side=face, **hit) for hit in side(*images, mm, flip, minimum, mask)
            )
        with (output / f"{key}.signs.json").open("x", encoding="utf-8") as stream:
            json.dump(rows, stream, indent=1, allow_nan=False)
        print(
            key,
            len(rows),
            "hits,",
            sum(r["counts"] for r in rows),
            "numerical candidates",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("minimum", type=float, nargs="?", default=0.4)
    args = parser.parse_args()
    try:
        main(args.items, args.output, args.minimum)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
