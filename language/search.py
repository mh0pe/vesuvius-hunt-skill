"""Portable version of the passage scan with shuffled and synthetic controls."""
import random
import numpy as np
import rowsearch as R
C = 3000000

def search(group, index, deep=0.05):
    T, st, end = index
    F = R.Scorer()
    W = dict(papyri=T[:end], all=T)

    # Preserve neighboring rows and signs at both sides of a chunk boundary.
    _, x0, l0 = group[0]
    pad = 62 + max(abs(l - l0) * R.LMAX + abs(round((x - x0) / R.MM))
                   for _, x, l in group)

    def chunks(g, t):
        for i in range(0, len(t), C):
            start = max(0, i - pad)
            yield (i, F.group(g, t[start:i + C + pad])[i - start:i - start + C])

    def job(g, where, count=False):
        t = W[where]
        best = -float('inf')
        m = 0.0
        if R.FAST is not None:
            import ctypes as ct
            acc = ct.c_double(0.0)
            for _, v in chunks(g, t):
                vc = np.ascontiguousarray(v, dtype=np.float32)
                q = float(R.FAST.top_and_sum(vc.ctypes.data, len(vc), ct.byref(acc)))
                if q > best:
                    best = q
            m = acc.value
            k = sum(
                int(R.FAST.atleast(np.ascontiguousarray(v, dtype=np.float32).ctypes.data, len(v), ct.c_float(best - 0.5)))
                for _, v in chunks(g, t)
            ) if count else 0
            return (best, k, float(np.log2(m / len(t) + 1e-30)))
        for _, v in chunks(g, t):
            best = max(best, float(v.max()))
            m += float(np.exp2(v, dtype='f8').sum())
        k = sum((int((v >= best - 0.5).sum()) for _, v in chunks(g, t))) if count else 0
        return (best, k, float(np.log2(m / len(t) + 1e-30)))

    def top(g, where, k):
        t = W[where]
        o = []
        for i, v in chunks(g, t):
            j = np.argpartition(-v, min(k * 8, len(v) - 1))[:k * 8]
            o += [(float(v[q]), int(q + i)) for q in j]
        o.sort(reverse=True)
        r = []
        for sc, q in o:
            if any((abs(q - z[1]) < 200 for z in r)):
                continue
            d = int(np.searchsorted(st, q, 'right') - 1)
            r.append((round(sc, 1), q, d, int(q - st[d])))
            if len(r) >= k:
                break
        return r

    def trueone(g, seed):
        rng = random.Random(seed)
        t = W['papyri']
        p, h = R.truth(g, t, rng)
        v = F.group(h, t)
        return (int((v > v[p] + 0.001).sum()), float(v[p]))
    NP, NT, NA = (200, 40, 199)
    g = group
    rng = random.Random(0)
    sh = [R.shuffled(g, rng) for _ in range(NP)]
    rp = job(g, 'papyri', True)
    zp = [job(h, 'papyri') for h in sh]
    tp = top(g, 'papyri', 5)
    tr = [trueone(g, i) for i in range(NT)]
    far = min(((1 + sum((z[i] >= rp[i] - 0.0001 for z in zp))) / (1 + NP) for i in (0, 2)))
    dp = far <= deep
    ra = job(g, 'all', True) if dp else None
    ta = top(g, 'all', 5) if dp else []
    za = []
    for h in sh[:NA] if dp else []:
        za.append(job(h, 'all'))
        if NA > 19 and min((sum((z[i] >= ra[i] - 0.0001 for z in za)) for i in (0, 2))) >= 10:
            break
    ch = lambda x, Z, i: round((1 + sum((z[i] >= x[i] - 0.0001 for z in Z))) / (1 + len(Z)), 3) if Z else None
    return dict(lines=[l for _, _, l in g], papyri=rp, papyri_chance_best=ch(rp, zp, 0), papyri_chance_mean=ch(rp, zp, 2), all=ra, all_chance_best=ch(ra, za, 0), all_chance_mean=ch(ra, za, 2), places_better_than_a_true_passage=int(np.median([c for c, _ in tr])), true_passage_first=round(float(np.mean([c == 0 for c, _ in tr])), 2), best_papyri=tp, best_all=ta, shuffles=[NP, len(za)])
