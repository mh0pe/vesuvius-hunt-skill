"""Lay a sheet level along its rows, average all depths and both ink readers, look, read, and count each line beside its mirror and back.
AI work: proposals, never readings; the picture decides a letter, never the word.

python3 readlevel.py lay OUT --rev 'maps/*__rev__*.png' --fwd 'maps/*__fwd__*.png' --mm 0.0384 [--bend sheet_bend.npz] [--window 0] [--line x0,y0,x1,y1]
    Supply one sheet with names ending __v3g__rev__+0.png and equivalent V5, face and depth tags.
    Use a fresh output prefix. The word stage reads only trusted local .read.pkl files.
    Lays window number i (80 mm wide, a new one every 60 mm) level along its rows and writes OUT.npz and the picture OUT.png (red ticks = rows, scale in mm)
    --line instead of rows: one line by hand, its middle from x0,y0 to x1,y1 in mm of the map as stored (for narrow strips)
python3 readlevel.py read OUT [processes]      four versions of the letter reader on every line: row, mirror, back -> OUT.read.pkl, and a list of the signs
python3 readlevel.py word OUT line 'x1,x2,...' [PHRASE ...]      the three numbers and the best words for signs at these places (mm)
"""

import os

[
    os.environ.setdefault(k, "1")
    for k in ("OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS")
]
import sys, glob, argparse, pickle, cv2, numpy as np

cv2.setNumThreads(1)
H = os.path.dirname(os.path.abspath(__file__))
L = H + "/.."
sys.path[:0] = [L + "/bent-rows", L + "/kit", H + "/../../bend-kit"]
import levelmap as LM, twocut as TW, fitrow as FR
from lad import Reader, readrow, turn, shares, signs
from multiprocessing import Pool
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from check_job import png_size, DEPTHS
from setup_models import checked, HASHES

SIZES = (0.9, 1.1, 1.35)
LET = FR.LET
IX = FR.IX
W_ = None


def words():
    global W_
    if W_ is None:
        W_ = FR.Words()
    return W_


def mean(files):
    arrays = []
    for f in files:
        image = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError("Unreadable or non-grayscale map")
        arrays.append(image.astype("f4"))
    ok = np.min(arrays, 0) > 0
    return np.where(ok, np.maximum(np.mean(arrays, 0), 1), 0).astype("f4")


def input_groups(front, back):
    """Require a single sheet, one revision per reader and all twenty maps."""
    seen, prefixes, faces, tags, size = (
        set(),
        set(),
        [],
        {"v3": set(), "v5": set()},
        None,
    )
    groups = []
    for pattern in (front, back):
        by_reader = {"v3": {}, "v5": {}}
        face_set = set()
        for name in sorted(glob.glob(pattern, recursive=True)):
            match = re.fullmatch(
                r"(.+)__(v[35][^_]*)__(rev|fwd)__([+-][048])\.png", Path(name).name
            )
            if not match:
                raise ValueError(
                    "Use a scoped glob of native sheet__reader__face__depth.png names."
                )
            prefix, tag, face, depth = match.groups()
            reader = tag[:2]
            if depth in by_reader[reader]:
                raise ValueError(
                    f"Duplicate {reader} depth {depth}. Narrow the map selection."
                )
            current = png_size(Path(name), f"{tag} {face} {depth}", seen)
            if size is not None and current != size:
                raise ValueError("Register the maps on a single grid.")
            size = current
            prefixes.add(prefix)
            face_set.add(face)
            tags[reader].add(tag)
            by_reader[reader][depth] = name
        if len(face_set) != 1 or any(
            set(group) != DEPTHS for group in by_reader.values()
        ):
            raise ValueError("Each face needs V3 and V5 at all five signed depths.")
        faces.append(face_set.pop())
        groups.extend(sorted(by_reader[r].values()) for r in ("v3", "v5"))
    if (
        len(prefixes) != 1
        or len(set(faces)) != 2
        or any(len(v) != 1 for v in tags.values())
    ):
        raise ValueError(
            "Both faces must identify one sheet and one variant per reader."
        )
    return groups


def lay(a):
    if not np.isfinite(a.mm) or a.mm <= 0 or a.window < 0:
        raise ValueError("Supply a positive scale and nonnegative window.")
    if any(Path(a.out + ext).exists() for ext in (".npz", ".png", ".read.pkl")):
        raise ValueError("Use a fresh layout prefix.")
    I = [mean(group) for group in input_groups(a.rev, a.fwd)]
    mm = a.mm
    if a.line:
        x0, y0, x1, y1 = [float(z) for z in a.line.split(",")]
        n = np.hypot(x1 - x0, y1 - y0)
        u = ((x1 - x0) / n, (y1 - y0) / n)
        X, Y = np.meshgrid(
            np.arange(int(n / mm)) * mm, np.arange(int(12 / mm)) * mm - 6
        )
        mx, my = (
            ((x0 + X * u[0] - Y * u[1]) / mm).astype("f4"),
            ((y0 + X * u[1] + Y * u[0]) / mm).astype("f4"),
        )
        M = [cv2.remap(q, mx, my, cv2.INTER_LINEAR, borderValue=0) for q in I]
        rows = [6.0]
        step = 0
    else:
        if a.bend:
            from bendkit import Bend

            b = Bend(a.bend)
            mm = float(np.load(a.bend)["mm_per_cell"]) / 32
            I = [b.straight(x)[0].astype("f4") for x in I]
        I = [np.where(x < 1, 0, x) for x in I]
        ok = np.min(I, 0) > 0
        xs = np.flatnonzero((I[0] > 0).any(0))
        s = xs[0] + int(60 * a.window / mm)
        e = min(xs[-1] + 1, s + int(82 / mm))
        I = [x[:, s:e] * ok[:, s:e] for x in I]
        m = np.where(ok[:, s:e], np.maximum((I[0] + I[1]) / 2, 1), 0).astype("f4")
        ys = np.flatnonzero((m > 0).mean(1) > 0.02)
        m = m[ys[0] : ys[-1] + 1]
        I = [x[ys[0] : ys[-1] + 1] for x in I]
        v_, O_ = TW.C.evidence(m, mm, "usual")
        v2, _ = TW.C.evidence(m, mm, "own")
        c = TW.course(v_, v2, O_, TW.STEPS)
        g = LM.level(m, mm, others=I, c=(c["x"], c["d"], c["step"], c))
        step = float(c["step"])
        rows = []
        for r in LM.B.rows(v_, O_, m.shape[0] * mm, c):
            J = np.flatnonzero(r["ink"] > 0)
            if len(J) > 2:
                rows.append(
                    r["k"] * step
                    + np.average(
                        r["y"][J] - (c["d"][J] + r["k"] * step), weights=r["ink"][J]
                    )
                    - g["v0"]
                )
        M = g["maps"][1:]
    np.savez_compressed(
        a.out + ".npz",
        maps=np.array(M, "f4"),
        mm=mm,
        rows=np.array(rows),
        step=step,
        checked_maps=20,
    )
    p = (M[0] + M[1]) / 2
    p = np.where(np.minimum(M[0], M[1]) > 0, p, 0)
    f = 0.75 / 0.03456
    z = np.where(p > 0, 255 * (1 - np.clip((p - 55) / 130, 0, 1)), 225).astype("u1")
    z = cv2.cvtColor(
        cv2.resize(z, None, fx=f * mm, fy=f * mm, interpolation=cv2.INTER_CUBIC),
        cv2.COLOR_GRAY2BGR,
    )
    z = cv2.copyMakeBorder(z, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for n, y in enumerate(rows):
        cv2.line(z, (0, int(y * f)), (14, int(y * f)), (0, 0, 255), 2)
        cv2.putText(z, str(n), (18, int(y * f) + 6), 0, 0.6, (0, 0, 255), 2)
    for k in range(0, int(p.shape[1] * mm) + 1, 5):
        cv2.line(
            z,
            (int(k * f), z.shape[0] - 24),
            (int(k * f), z.shape[0] - 16),
            (0, 0, 255),
            2,
        )
        cv2.putText(
            z, str(k), (int(k * f) + 3, z.shape[0] - 5), 0, 0.45, (0, 0, 255), 1
        )
    cv2.imwrite(a.out + ".png", z)
    print(
        "line distance",
        round(step, 2),
        "rows at",
        np.round(rows, 1),
        "mm; picture",
        a.out + ".png",
    )


def job(z):
    out, v, face = z
    d = np.load(out + ".npz")
    mm = float(d["mm"])
    M = d["maps"][:2] if face != "back" else d["maps"][2:]
    M = [turn(x, 0 if face == "row" else 2).copy() for x in M]
    ok = np.minimum(M[0], M[1]) > 0
    W = ok.shape[1] * mm
    rd = Reader(L + f"/kit/B2_f{v}.onnx", 1)
    o = {}
    for n, y in enumerate(d["rows"]):
        x = (
            np.flatnonzero(
                ok[max(0, int((y - 1.5) / mm)) : int((y + 1.5) / mm)].mean(0) > 0.3
            )
            if len(d["rows"]) > 1
            else np.array([0, ok.shape[1] - 1])
        )
        if len(x) < 2 or (x[-1] - x[0]) * mm < 6:
            continue
        o[n] = dict(
            y=float(y),
            W=W,
            F={
                s: (
                    lambda F: dict(
                        t=F["t"].astype("f8"), P=F["P"].astype("f8"), cov=F["cov"]
                    )
                )(
                    readrow(
                        M,
                        ok,
                        mm,
                        (9.0, 0.0, float(y), float(x[0] * mm), float(x[-1] * mm)),
                        s,
                        rd,
                        step=0.6,
                        dys=(-0.35, 0, 0.35),
                    )
                )
                for s in SIZES
            },
        )
    return v, face, o


def G(q):
    return FR.fit(
        np.stack([FR.lik(dict(p=x), words().f) for x in np.maximum(q, 0.001)]),
        words(),
        best=1,
        keep=1,
    )[2]


def own(Fs, lo, hi):
    b = None
    for s, F in Fs.items():
        T = np.array([t for t in signs(F) if lo <= F["t"][t] <= hi], int)
        if len(T):
            q = shares(F, T)
            z = float((q.max(1) ** 2).sum())
            b = (z, q, F["t"][T]) if b is None or z > b[0] else b
    return (b[1], b[2]) if b else (np.zeros((0, 24)), np.zeros(0))


def at_places(Fs, at, r=0.6):
    "shares at given places, each may move .6 mm; letter size chosen for this side alone"
    o = {}
    for s, F in Fs.items():
        q = []
        for a in at:
            I = np.flatnonzero(np.abs(F["t"] - a) <= r + 1e-6)
            if not len(I):
                raise ValueError("A sign falls outside the row or one of its controls.")
            k = I[int(F["P"][I][:, :24].max(1).argmax())]
            if "cov" not in F or not F["cov"][k]:
                raise ValueError(
                    "Unsupported sign or control. Recheck the maps and rerun lay and read."
                )
            q.append(F["P"][max(0, k - 1) : k + 2, :24].max(0))
        o[s] = np.array(q)
    return o[max(o, key=lambda s: float((o[s].max(1) ** 2).sum()))]


S3 = ("row", "mirror", "back")
name = lambda r: (
    f"{LET[r.argmax()]}{r.max() * 100:.0f}"
    + ("/" + LET[np.argsort(-r)[1]] if np.sort(r)[-2] > 0.3 * r.max() else "")
)


def read(out, P):
    with np.load(out + ".npz", allow_pickle=False) as data:
        if "checked_maps" not in data or int(data["checked_maps"]) != 20:
            raise ValueError("Rebuild the layout with the full map checks.")
    for fold in range(4):
        checked(Path(L) / "kit" / f"B2_f{fold}.onnx", HASHES[fold])
    if Path(out + ".read.pkl").exists():
        raise ValueError("Use a fresh output prefix for this run.")
    with Pool(P) as p:
        R = p.map(job, [(out, v, f) for f in S3 for v in range(4)], chunksize=1)
    D = {}
    for f in S3:
        q = [o for v, g, o in R if g == f]
        D[f] = {
            n: dict(
                q[0][n],
                F={
                    s: dict(
                        t=q[0][n]["F"][s]["t"],
                        P=np.mean([o[n]["F"][s]["P"] for o in q], 0),
                        cov=np.logical_and.reduce([o[n]["F"][s]["cov"] for o in q]),
                    )
                    for s in SIZES
                },
            )
            for n in q[0]
        }
    with open(out + ".read.pkl", "xb") as handle:
        pickle.dump(D, handle)
    for n, A in D["row"].items():
        x, at = own(A["F"], -1, 1e9)
        print(f"line {n} at {A['y']:.1f} mm")
        for J in np.split(np.arange(len(at)), np.flatnonzero(np.diff(at) >= 7.5) + 1):
            if len(J):
                W = A["W"]
                g = [
                    own(
                        D[f][n]["F"],
                        *(
                            (at[J[0]] - 1, at[J[-1]] + 1)
                            if f == "row"
                            else (W - at[J[-1]] - 1, W - at[J[0]] + 1)
                        ),
                    )[0]
                    if n in D[f]
                    else []
                    for f in S3
                ]
                print(
                    "   ",
                    " ".join(f"{at[j]:.0f}:{name(x[j])}" for j in J),
                    "| Greek row, mirror, back",
                    " ".join(f"{G(u):.1f}" if 3 < len(u) < 17 else "-" for u in g),
                )


def word(out, n, at, ph):
    with open(out + ".read.pkl", "rb") as handle:
        D = pickle.load(handle)
    if any(n not in D.get(f, {}) for f in S3):
        raise ValueError(
            "An aligned row, mirror and back are all required for a word comparison."
        )
    at = np.array([float(a) for a in at.split(",")])
    W = D["row"][n]["W"]
    if not 3 <= len(at) <= 16 or not np.isfinite(at).all() or np.any(np.diff(at) <= 0):
        raise ValueError("Give 3 to 16 increasing sign centers in millimetres.")
    if at[0] < 0 or at[-1] >= W or any(D[f][n]["W"] != W for f in S3):
        raise ValueError("All three views must cover these sign centers.")
    if any(set(D[f][n]["F"]) != set(SIZES) for f in S3):
        raise ValueError("Incomplete row scales. Repeat the row check.")
    Q = {f: at_places(D[f][n]["F"], at if f == "row" else (W - at)[::-1]) for f in S3}
    if any(not np.isfinite(q).all() for q in Q.values()):
        raise ValueError("Non-finite sign scores.")
    g = {f: G(q) for f, q in Q.items()}
    if not all(np.isfinite(v) for v in g.values()):
        raise ValueError("Missing comparison score.")
    k = len(at)
    need = 0.34 if k <= 4 else 0.51 if k <= 6 else 0.56 if k <= 8 else 0.66
    lead = g["row"] - max(g["mirror"], g["back"])
    print(
        "Greek row, mirror, back",
        " ".join(f"{v:.2f}" for v in g.values()),
        f"| lead {lead:.2f}, minimum {need}",
        "numerical lead" if lead >= need else "open" if lead > 0 else "fails",
        "|",
        " ".join(name(r) for r in Q["row"]),
    )
    w = words()
    for nm, T in (
        ("words", w.W.get(k)),
        ("ends", w.SUF.get(k)),
        ("starts", w.PRE.get(k)),
    ):
        if T is None or not len(T[0]):
            continue
        f = {
            a: np.exp(np.log(np.maximum(q, 0.01))[np.arange(k)[None], T[1]].mean(1))
            for a, q in Q.items()
        }
        o = np.argsort(-f["row"])[:8]
        print(
            "  ",
            nm,
            f"({len(T[0])}):",
            " ".join(f"{T[0][j]} {f['row'][j]:.2f}" for j in o),
            "| best on",
            ", ".join(f"{a} {f[a].max():.2f}" for a in f if a != "row"),
        )
    for t in ph:
        if len(t) != k or any(c not in IX for c in t.replace("Ϲ", "Σ")):
            raise ValueError(
                "Each alternative must give one Greek capital per supplied sign."
            )
        v = [Q["row"][a, IX[c]] for a, c in enumerate(t.replace("Ϲ", "Σ"))]
        print(
            "  ",
            t,
            f"{np.exp(np.log(np.maximum(v, 0.01)).mean()):.2f}",
            " ".join(f"{c}{x * 100:.0f}" for c, x in zip(t, v)),
        )


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "lay":
        p = argparse.ArgumentParser()
        p.add_argument("out")
        p.add_argument("--rev", required=True)
        p.add_argument("--fwd", required=True)
        p.add_argument("--mm", type=float, required=True)
        p.add_argument("--bend")
        p.add_argument("--window", type=int, default=0)
        p.add_argument("--line")
        lay(p.parse_args(sys.argv[2:]))
    elif c == "read":
        read(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif c == "word":
        word(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:])
    else:
        print(__doc__)
