"""Exercise local language controls, with an optional wholly synthetic image fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(*args, fail=False):
    p = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, text=True, capture_output=True)
    if (p.returncode == 0) == fail:
        raise RuntimeError(f"Unexpected exit from {args[0]}\n{p.stdout[-500:]}\n{p.stderr[-1350:]}")


def verify(directory):
    meta = json.loads((directory/"language-assets.json").read_text())
    assert meta["mode"] == "demo"
    for name, digest in meta["sha256"].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Asset verification failed for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true", help="Require installed fold 3 and score synthetic crops.")
    parser.add_argument("--keep", type=Path, help="Save the synthetic run in a new external directory.")
    args = parser.parse_args()
    if args.keep and (args.keep.resolve().is_relative_to(ROOT) or args.keep.exists()):
        parser.error("Choose a new folder outside this checkout.")

    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", TH="1")
    run("language/test_local.py")
    with tempfile.TemporaryDirectory(prefix="hunt-smoke-") as d:
        work = args.keep.resolve() if args.keep else Path(d)
        if args.keep:
            work.mkdir(mode=0o700, parents=True)
        os.environ["HUNT_LANGUAGE_DIR"] = str(work/"language")
        run("language/build_assets.py", "--demo")
        verify(work/"language")
        rows = work / "rows.json"
        rows.write_text(json.dumps({"rows": [{"line": 1, "slots": [
            {"x": 3*i, "p": {c: .82, "Ν": .15}} for i, c in enumerate("ΑΞΒΖ")]}]}))
        run("language/context.py", rows, work/"scores", "--fit", "--order")
        if not (work/"scores/plan.json").exists():
            raise RuntimeError("Language run produced no plan")
        print("Verified synthetic language assets, word fitting, order test and synthetic passage search.")
        run("scripts/guards_demo.py", work/"guards")
        print("Verified run guards, null audit, blind pack and lost-letter table on a made-up sheet.")
        if not args.images:
            return
        from PIL import Image
        import numpy as np
        run("scripts/setup_models.py", "--check", "--fold", "3")
        (work/"maps").mkdir()
        job = json.loads((ROOT/"examples/job.json").read_text())
        job["signs"] = {"sample": [160, 160]}
        rng = np.random.default_rng(142)
        for pattern in job["maps"].values():
            for face in ("rev", "fwd"):
                for depth in job["depths"]:
                    image = rng.integers(3, 24, (320, 320), dtype=np.uint8)
                    image[138:181,150:156] = 121
                    image[135:143,144:177] = 145
                    Image.fromarray(image).save(work/pattern.format(face=face,d=depth))
        spec = work/"job.json"
        spec.write_text(json.dumps(job))
        run("scripts/check_job.py", spec, "--scroll", "demo")
        run("scripts/check_job.py", spec, "--scroll", "172", fail=True)
        target = work/"check.json"
        run("kit/letters/letter_rule.py", spec, target, "--scroll", "demo")
        scores = json.loads(target.read_text())["sample"]
        for k in ["written","back","mirror"]:
            assert len(scores[k]["p"]) == 24
            if len(scores[k]["readers"]) != 2 or not 0 <= scores[k]["share"] <= 1:
                raise RuntimeError("Malformed control result")
        assert scores["fold_checked"] and not scores["provisional"]
        assert scores["passes"] == (scores["status"] == "numerical_pass")
        run("kit/letters/letter_rule.py", spec, target, "--scroll", "demo", fail=True)
        print("Verified synthetic 20-map job, wrong-fold rejection and all three control outputs.")


if __name__ == "__main__":
    main()
