#!/usr/bin/env python3
"""Preflight a local letter_rule.py job without loading a model or contacting a service."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import zlib


DEPTHS = {"-8", "-4", "+0", "+4", "+8"}
READERS = {"v3", "v5"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(items):
    obj = dict(items)
    require(len(items) == len(obj), "Duplicate JSON object key.")
    return obj


def scroll_key(scroll):
    require(isinstance(scroll, str), "Give a scroll identifier as text.")
    key = re.sub(r"[. _-]", "", scroll).upper().removeprefix("PHERC").lstrip("0")
    require(re.fullmatch("[A-Z0-9]+", key), "Give a scroll identifier with --scroll.")
    return key


def fold_for(scroll):
    key = scroll_key(scroll)
    return {"172": 0, "139": 1, "500P2": 2, "9B": 2}.get(key, 3)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_fields(job, scroll, provisional):
    require(isinstance(job, dict), "Expected a JSON object.")
    require(
        type(job.get("fold")) is int and job["fold"] in range(4),
        "Give a B2 fold from 0 to 3.",
    )
    if "scroll" in job and scroll is not None:
        require(
            scroll_key(job["scroll"]) == scroll_key(scroll),
            "Job and command disagree on scroll.",
        )
    if scroll is not None:
        fold = fold_for(scroll)
        require(job["fold"] == fold, f"This scroll requires B2 fold {fold}.")
    require(
        not os.environ.get("READER"),
        "Unset READER to avoid overriding the assigned fold.",
    )
    require(
        (job.get("written"), job.get("back")) in (("rev", "fwd"), ("fwd", "rev")),
        "Use opposite written and back labels, rev and fwd.",
    )
    for key in ("mirror", "turn"):
        require(type(job.get(key)) is bool, f"Set {key} explicitly to true or false.")
    require(finite(job.get("mm")) and job["mm"] > 0, "Give positive mm per map pixel.")
    maps, depths = job.get("maps"), job.get("depths")
    require(
        isinstance(maps, dict) and maps and maps.keys() <= READERS,
        "Use map keys v3 and v5.",
    )
    require(
        isinstance(depths, list)
        and depths
        and all(isinstance(d, str) and d in DEPTHS for d in depths)
        and len(depths) == len(set(depths)),
        "Depths must be unique strings from -8, -4, +0, +4, +8.",
    )
    if not provisional:
        require(
            maps.keys() == READERS and set(depths) == DEPTHS,
            "Full jobs need both readers and all five depths.",
        )
    for reader, pattern in maps.items():
        require(
            isinstance(pattern, str)
            and "{face}" in pattern
            and "{d}" in pattern
            and not re.search(r"[{}]", pattern.replace("{face}", "").replace("{d}", ""))
            and "://" not in pattern
            and not pattern.startswith(("//", "\\\\")),
            f"{reader} needs a local path template with {{face}} and {{d}}.",
        )
        tag = re.search(r"__(v[35])[^_]*__", Path(pattern).name.lower())
        require(
            not tag or tag[1] == reader,
            f"{reader} conflicts with the filename reader tag.",
        )


def png_size(path, label, seen):
    """Stream PNG chunks to verify their checksums, without expanding a large sheet."""
    try:
        info = path.stat()
        identity = info.st_dev, info.st_ino
        require(stat.S_ISREG(info.st_mode), f"{label} requires a regular file.")
        require(identity not in seen, f"{label} reuses another map file.")
        seen.add(identity)
        with path.open("rb") as stream:
            content = hashlib.sha256()
            require(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"{label} requires a PNG.")
            size, has_data = None, False
            while True:
                length, kind = struct.unpack(">I4s", stream.read(8))
                if size is None:
                    require(
                        kind == b"IHDR" and length == 13,
                        f"{label} has no valid PNG header.",
                    )
                else:
                    require(kind != b"IHDR", f"{label} has duplicate PNG headers.")
                require(
                    kind not in (b"eXIf", b"acTL", b"tRNS"),
                    f"{label} needs a plain PNG without EXIF, animation or transparency.",
                )
                crc = zlib.crc32(kind)
                while length:
                    block = stream.read(min(length, 1024 * 1024))
                    require(block, f"{label} is truncated.")
                    length -= len(block)
                    crc = zlib.crc32(block, crc)
                    if kind == b"IDAT":
                        content.update(block)
                    if kind == b"IHDR":
                        w, h, bits, color, compression, filtering, interlace = (
                            struct.unpack(">IIBBBBB", block)
                        )
                        require(
                            w
                            and h
                            and bits == 8
                            and color == compression == filtering == 0
                            and interlace <= 1,
                            f"{label} needs an 8-bit grayscale PNG.",
                        )
                        size = w, h
                    if kind == b"IDAT":
                        has_data = True
                require(
                    crc == struct.unpack(">I", stream.read(4))[0],
                    f"{label} failed its PNG checksum.",
                )
                if kind == b"IEND":
                    require(has_data, f"{label} lacks image data.")
                    digest = content.digest()
                    require(
                        digest not in seen,
                        f"{label} repeats the encoded pixels of another map.",
                    )
                    seen.add(digest)
                    return size
    except (OSError, struct.error) as exc:
        raise ValueError(f"{label} is missing, inaccessible or truncated.") from exc


def check_signs(signs, width, height):
    require(
        isinstance(signs, dict) and signs, "Supply named signs in stored map pixels."
    )
    for i, (name, point) in enumerate(signs.items(), 1):
        require(
            name.strip()
            and isinstance(point, list)
            and len(point) in (2, 3, 4)
            and all(finite(v) for v in point),
            f"Sign {i} needs a point, point and slope, or box.",
        )
        x, y = point[:2]
        require(
            0 <= x < width and 0 <= y < height,
            f"Sign {i} starts outside the stored grid.",
        )
        if len(point) == 4:
            require(
                x < point[2] <= width and y < point[3] <= height,
                f"Sign {i} requires an ordered, nonempty box inside the grid.",
            )


def validate(source, scroll=None, provisional=False):
    """Apply the same local checks for the CLI and the actual scorer."""
    source = Path(source).absolute()
    job = json.loads(
        source.read_text(encoding="utf-8"), object_pairs_hook=unique_object
    )
    require(isinstance(job, dict), "Expected a JSON object.")
    if scroll is None and "scroll" in job:
        scroll = job["scroll"]
        scroll_key(scroll)
    check_fields(job, scroll, provisional)
    seen, size = set(), None
    for reader, template in job["maps"].items():
        for face in (job["written"], job["back"]):
            for depth in job["depths"]:
                path = source.parent / template.format(face=face, d=depth)
                label = f"{reader} {face} {depth}"
                current = png_size(path, label, seen)
                require(
                    size is None or size == current,
                    f"{label} has a different grid size.",
                )
                size = current
    check_signs(job.get("signs"), *size)
    return job, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "job", type=Path, help="local JSON job with paths relative to its directory"
    )
    parser.add_argument(
        "--scroll", required=True, help="target identifier for the B2 fold check"
    )
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="allow a declared subset of readers or depths for scouting only",
    )
    args = parser.parse_args()
    print(
        "Only check files approved by the owner, including both faces and the entire footprint. "
        "This tool cannot grant permission or clear a hold.",
        file=sys.stderr,
    )
    try:
        job, size = validate(args.job, args.scroll, args.provisional)
    except OSError:
        parser.error("Cannot open the local job file.")
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    status = "PROVISIONAL scouting only" if args.provisional else "Full input structure"
    count = 2 * len(job["maps"]) * len(job["depths"])
    print(
        f"{status} OK. {count} PNGs, {size[0]} × {size[1]} pixels, "
        f"{len(job['signs'])} signs, B2 fold {job['fold']}."
    )
    print(
        f"Declared written={job['written']} back={job['back']} "
        f"mirror={job['mirror']} turn={job['turn']}."
    )
    print(
        "Verify orientation against geometry, registration, support, pixel values and model identity "
        "separately. PNG checks cover structure and checksums only."
    )


if __name__ == "__main__":
    main()
