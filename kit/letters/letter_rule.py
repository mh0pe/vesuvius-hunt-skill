"""Score local B2 sign proposals on written, mirrored and registered back views.

python kit/letters/letter_rule.py job.json scores.json --scroll "$SCROLL"

See examples/job.json. A point is [x,y] or [x,y,slope_degrees] in stored
pixels. A box [x0,y0,x1,y1] supplies only its center. The scorer repeats
preflight. Add --provisional for an incomplete set of readers or depths.
The rule takes the best of 75 placements on each map. Each result also says
whether the letter holds on the average of all 75.
Without --scroll or a job.scroll identifier, results remain provisional.
Only a visual review of the marks and physical controls can support a reading.
"""

import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "2")

import cv2
import numpy as np
import onnxruntime as rt
from scipy.ndimage import gaussian_filter as G, map_coordinates as mc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from check_job import validate
from setup_models import HASHES, checked

LET = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
SAME = set("ΑΔΗΘΙΛΜΟΠΤΥΦΧΨΩ")
OF = np.array([-0.4, -0.2, 0, 0.2, 0.4])
SCALES = (0.9, 1.1, 1.35)
g = np.arange(64) - 31.5


def norm(a, ok):
    v = a[ok]
    if not len(v):
        raise ValueError("Map has no usable support at this scale.")
    lo, hi = np.percentile(v, 35), np.percentile(v, 99.0)
    return np.clip(0.13 + 0.80 * (a - lo) / max(hi - lo, 25), 0, 1) * ok


def reader(fold):
    model = ROOT / "kit" / "ladder" / "kit" / f"B2_f{fold}.onnx"
    if not model.is_file():
        raise ValueError(
            f"Missing {model.name}. Run scripts/setup_models.py --fold {fold}."
        )
    checked(model, HASHES[fold])
    options = rt.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("TH", "4"))
    return rt.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def onemap(S, a, P, mm, flip, turn, *, with_support=False):
    """Keep the original best of 75 placements and audit its support separately.

    With support, also return the shares averaged over all 75 placements.
    """
    ok = a > 0
    crops, bounds = [], []
    for s in SCALES:
        k = s / 11 / mm
        w = G(ok.astype("f4"), 0.42 * k) > 0.5
        M = norm(G(a, 0.42 * k), w).astype("f4")
        for x, y, an in P:
            t = np.radians(an + (180 if turn else 0))
            U, V = np.meshgrid(g * k * (-1 if flip else 1), g * k)
            for dy in OF:
                for dx in OF:
                    yy = y + dy / mm + U * np.sin(t) + V * np.cos(t)
                    xx = x + dx / mm + U * np.cos(t) - V * np.sin(t)
                    crops.append(mc(M, [yy, xx], order=1, mode="constant"))
                    bounds.append(
                        (
                            np.floor(xx.min()),
                            np.floor(yy.min()),
                            np.ceil(xx.max()),
                            np.ceil(yy.max()),
                        )
                    )
    X = np.stack(crops)[:, None].astype("f4")
    Y = np.concatenate(
        [S.run(None, {"x": X[b : b + 128]})[0][:, :24] for b in range(0, len(X), 128)]
    )
    if not np.isfinite(Y).all():
        raise ValueError("Non-finite B2 scores.")
    Y = Y.reshape(3, len(P), 25, 24).transpose(1, 0, 2, 3).reshape(len(P), 75, 24)
    best = Y.max(2).argmax(1)
    scores = Y[np.arange(len(P)), best]
    if not with_support:
        return scores
    # A conservative rectangle encloses all interpolation samples of the
    # selected rotated crop. Zero pixels and off-map margins are unsupported.
    boxes = np.asarray(bounds).reshape(3, len(P), 25, 4)
    supported = []
    for i, j in enumerate(best):
        x0, y0, x1, y1 = map(int, boxes[j // 25, i, j % 25])
        supported.append(
            0 <= x0 <= x1 < a.shape[1]
            and 0 <= y0 <= y1 < a.shape[0]
            and ok[y0 : y1 + 1, x0 : x1 + 1].all()
        )
    return scores, np.array(supported, dtype=bool), Y.mean(1)


def rule(P):
    """Report the original numerical test before control and coverage checks."""
    m = P.mean((0, 1))
    o = m.argsort()[::-1]
    top = o[0]
    n = int((P.mean(0).argmax(1) == top).sum())
    need = 3 if P.shape[1] >= 5 else P.shape[1]
    leaders = P.mean(1).argmax(1)
    numerical = bool(
        m[top] >= 0.5 and m[top] >= 2 * m[o[1]] and (leaders == top).all() and n >= need
    )
    return dict(
        letter=LET[top],
        share=round(float(m[top]), 3),
        second=LET[o[1]],
        second_share=round(float(m[o[1]]), 3),
        readers=[LET[i] for i in leaders],
        depths_that_lead=n,
        numerical_pass=numerical,
        p=m.tolist(),
    )


def on_average(P):
    """Put the shares averaged over all placements through the same numerical test."""
    keep = "letter", "share", "second", "second_share", "numerical_pass"
    result = rule(P)
    return {k: result[k] for k in keep}


def holds(view):
    """Does the letter that passes at its best placement also pass on average?"""
    average = view["average"]
    return bool(
        view["numerical_pass"]
        and average["numerical_pass"]
        and average["letter"] == view["letter"]
    )


def decide(views, provisional=False):
    """Apply coverage and back vetoes without changing the scores."""
    written, back, mirror = [views[k] for k in ("written", "back", "mirror")]
    notes = []
    veto = bool(back["numerical_pass"] and back["letter"] == written["letter"])
    upright = written["letter"] == "Ι"
    if upright:
        notes.append("Iota represents an upright stroke only.")
    if written["letter"] in SAME:
        notes.append("The shape may be symmetric. Check direction independently.")
    if veto:
        notes.append("The registered back passes with the same name.")
    if written["numerical_pass"] and not holds(written):
        notes.append("Passes only at the best placement, not on average. Treat as a lead.")
    if not all(view["supported"] for view in views.values()):
        provisional = True
        notes.append(
            "At least one selected crop contains unsupported or off-map pixels."
        )
    if provisional:
        status = "provisional"
    elif veto:
        status = "vetoed"
    elif not written["numerical_pass"]:
        status = "open"
    elif upright:
        status = "upright_only"
    else:
        status = "numerical_pass"
    written["passes"] = status == "numerical_pass"
    for control in (mirror, back):
        control["passes"] = control["numerical_pass"] and not provisional
    return dict(
        views,
        status=status,
        passes=written["passes"],
        holds_on_average=written["passes"] and holds(written),
        veto=veto,
        provisional=bool(provisional),
        note=notes,
    )


def main(job, out=None, *, scroll=None, provisional=False):
    source = Path(job).absolute()
    J, size = validate(source, scroll, provisional)
    if out and Path(out).exists():
        raise ValueError("Use a new output filename.")
    mm, mir, turn = J["mm"], J["mirror"], J["turn"]
    S = reader(J["fold"])
    names = list(J["signs"])
    points = [
        ((v[0] + v[2]) / 2, (v[1] + v[3]) / 2, 0.0)
        if len(v) == 4
        else (v[0], v[1], v[2] if len(v) > 2 else 0.0)
        for v in J["signs"].values()
    ]
    readers, depths = list(J["maps"]), J["depths"]
    fold_checked = scroll is not None or "scroll" in J
    scores, averages, support = {}, {}, {}
    for side, face, flip in (
        ("written", J["written"], mir),
        ("mirror", J["written"], not mir),
        ("back", J["back"], not mir),
    ):
        batch, mean, covered = [], [], []
        for name in readers:
            for d in depths:
                path = source.parent / J["maps"][name].format(face=face, d=d)
                a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if a is None or a.shape != size[::-1] or a.dtype != np.uint8:
                    raise ValueError(
                        f"Cannot decode {name} {face} {d} on the expected grid."
                    )
                q, valid, average = onemap(
                    S, a.astype("f4"), points, mm, flip, turn, with_support=True
                )
                batch.append(q)
                mean.append(average)
                covered.append(valid)
        shape = len(readers), len(depths), len(names), 24
        scores[side] = np.stack(batch).reshape(shape)
        averages[side] = np.stack(mean).reshape(shape)
        support[side] = np.stack(covered).all(0)
    results = {}
    for i, name in enumerate(names):
        views = {
            k: dict(
                rule(v[:, :, i]),
                supported=bool(support[k][i]),
                average=on_average(averages[k][:, :, i]),
            )
            for k, v in scores.items()
        }
        result = decide(views, provisional or not fold_checked)
        result.update(
            fold=J["fold"],
            fold_checked=fold_checked,
            reader_order=readers,
            depths=depths,
            alphabet=LET,
        )
        if not fold_checked:
            result["note"].append("No scroll supplied for fold verification.")
        if provisional:
            result["note"].append("Scouting run only.")
        results[name] = result
        w, m, b = [views[k] for k in ("written", "mirror", "back")]
        print(
            f"{name} {result['status']} {w['letter']} {w['share']:.3f} "
            f"next {w['second']} {w['second_share']:.3f} "
            f"depths {w['depths_that_lead']}/{len(depths)} "
            f"average {w['average']['letter']} {w['average']['share']:.3f} "
            f"mirror {m['letter']} {m['share']:.3f} back {b['letter']} {b['share']:.3f}",
            *result["note"],
        )
    print("Scores require visual and physical review.")
    if out:
        with Path(out).open("x", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=1, allow_nan=False)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--scroll", help="Scroll identifier for fold verification")
    parser.add_argument(
        "--provisional", action="store_true", help="Allow scouting with incomplete maps"
    )
    args = parser.parse_args()
    try:
        main(args.job, args.out, scroll=args.scroll, provisional=args.provisional)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
