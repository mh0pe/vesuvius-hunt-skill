"""Show the run check, null audit, blind pack and lost-letter table on a made-up sheet.

python -B scripts/guards_demo.py "$WORK/guards-demo"

The sheet is drawn here. The letter scores and the readers' answers are made up
too, so the demo needs no model and says nothing about how well B2 reads.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import blind_pack
import check_run
import null_audit
import where_lost

ROOT = Path(__file__).resolve().parents[1]
# The drawn letter, its strength, and what the made-up letter score says about it.
ROW = {
    "p1": ("E", 210, "Ε", 0.81),
    "p2": ("K", 210, "Κ", 0.77),
    "k1": ("E", 210, "Ε", 0.90),
    "p3": ("P", 200, "Ρ", 0.69),
    "k2": ("K", 12, "Ι", 0.31),
    "p4": ("O", 200, "Ο", 0.72),
    "k4": ("N", 190, "Η", 0.62),
    "k5": ("B", 210, "Β", 0.74),
}
KNOWN = {"k1": "Ε", "k2": "Κ", "k3": "Β", "k4": "Ν", "k5": "Β"}


def save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=1)
    path.write_text(text, encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sheet(folder):
    """Draw 20 maps of one row, with missing papyrus on the right, and their job."""
    (folder / "maps").mkdir(parents=True)
    job = check_run.read(ROOT / "examples/job.json")
    job.update(
        scroll="demo",
        sheet="sheet",
        mm=0.04,
        signs={name: [115 + 88 * i, 250] for i, name in enumerate(ROW)},
        wanted={"row": [20, 170, 820, 330]},
        known={"ink": {"upright of k5": [709, 250]}, "bare": {"below p1": [115, 400]}},
    )
    drawn, font = np.zeros((500, 900), np.uint8), cv2.FONT_HERSHEY_SIMPLEX
    for name, (letter, strength, *_) in ROW.items():
        (w, h), _ = cv2.getTextSize(letter, font, 3.3, 13)
        x, y = job["signs"][name]
        cv2.putText(drawn, letter, (x - w // 2, y + h // 2), font, 3.3, strength, 13)
    rng = np.random.default_rng(1)
    for face, depth, path in check_run.files(folder / "job.json", job):
        fade = (1 - abs(int(depth)) / 40) * (face == job["written"])
        image = drawn * fade + rng.normal(28, 9, drawn.shape)
        image = cv2.GaussianBlur(image, (0, 0), 2).clip(1, 255).round()
        image[:, 845:] = 0
        cv2.imwrite(str(path), image.astype(np.uint8))
    lines = [f"{sha256(p)}  maps/{p.name}\n" for p in sorted((folder / "maps").iterdir())]
    (folder / "maps.sha256").write_text("".join(lines), encoding="utf-8")
    save(folder / "job.json", job)
    return job


def scores(job, said):
    """Write made-up results in the form of letter_rule.py."""
    common = dict(fold=job["fold"], reader_order=list(job["maps"]), depths=job["depths"])
    return {
        name: {
            "written": {"letter": letter, "share": share},
            "status": "numerical_pass" if share >= 0.5 else "open",
            "passes": share >= 0.5,
            "holds_on_average": share >= 0.6,
            "provisional": False,
            **common,
        }
        for name, (letter, share) in said.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new folder outside this checkout")
    args = parser.parse_args(argv)
    try:
        work = check_run.outside(args.folder)
        job = sheet(work)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    w = f"{work}/"

    def run(tool, *words):
        shown = " ".join(words).replace(w, "$WORK/")
        print(f"\n$ python scripts/{tool.__name__}.py {shown}")
        tool.main(words)

    print("Before the run")
    run(null_audit, "make", w + "job.json", w + "null")
    save(work / "run.json", check_run.read(ROOT / "examples/run.json"))
    run(check_run, "before", w + "run.json")
    provider = work / "provider.txt"  # stands for the provider's own answer
    provider.write_text("demo-machine running\ndemo-disk 20 GB\n", encoding="utf-8")
    run(check_run, "list", w + "run.json", "--", "cat", w + "provider.txt")

    print("\nHow often does noise pass?")
    save(work / "known.json", KNOWN)
    said = {"scores": {name: row[2:] for name, row in ROW.items()}}
    for control in ("mirror", "back", "shifted"):
        names = check_run.read(work / "null" / f"{control}.json")["signs"]
        said[control] = dict.fromkeys(names, ("Ο", 0.22))
    said["mirror"]["p4"], said["shifted"]["p2 shifted 1"] = ("Ο", 0.70), ("Τ", 0.55)
    for name, values in said.items():
        save(work / f"{name}.json", scores(job, values))
    controls = [f"{name}={w}{name}.json" for name in list(said)[1:]]
    run(null_audit, "count", w + "scores.json", *controls, "--without", w + "known.json")

    print("\nWhich step lost a known letter?")
    save(work / "ladder.json", {"k1": "Ε", "k4": "Ν", "k5": "Β"})
    steps = f"letter={w}scores.json", f"ladder={w}ladder.json"
    run(where_lost, w + "known.json", "--job", w + "job.json", *steps)

    print("\nTwo blind readers, a careful one and one that sees letters everywhere")
    proposed = {name: ROW[name][2] for name in ("p1", "p2", "p3", "p4")}
    save(work / "letters.json", {"proposed": proposed, "known": {"k1": "Ε", "k5": "Β"}})
    pack = w + "pack", w + "key.json", "--letters", w + "letters.json"
    run(blind_pack, "make", w + "job.json", *pack)
    key = check_run.read(work / "key.json")
    for reader, other in (("careful", "-"), ("eager", {"Τ": 60, "-": 40})):
        answers = {n: item["letter"] or other for n, item in key["items"].items()}
        answers = {"pack": key["pack"], "reader": reader, "answers": answers}
        save(work / f"{reader}.json", answers)
    run(blind_pack, "score", w + "key.json", w + "careful.json", w + "eager.json")

    print("\nAfter the run")
    line = f"{sha256(work / 'scores.json')}  scores.json\n"
    (work / "results.sha256").write_text(line, encoding="utf-8")
    provider.write_text("no machines, no disks\n", encoding="utf-8")
    run(check_run, "list", w + "run.json", "--", "cat", w + "provider.txt")
    run(check_run, "after", w + "run.json")


if __name__ == "__main__":
    main()
