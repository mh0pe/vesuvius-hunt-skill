"""Letter weights, row geometry and controls for the local passage search.

Optionally accelerates inner loops via language/libfast_search.so compiled from
language/fast_search.c (set HUNT_DISABLE_FAST_SEARCH=1 to force NumPy/SciPy).
"""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

AB = 'ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ'
IX = {c: i for i, c in enumerate(AB)}
MM = 3.0
LMIN, LMAX = (14, 34)


def _load_fast():
    if os.environ.get("HUNT_DISABLE_FAST_SEARCH") == "1":
        return None
    so = Path(__file__).resolve().with_name("libfast_search.so")
    if not so.is_file():
        try:
            from vesuvius_core import fast_search as _vfs  # type: ignore
            return _vfs.load_lib()
        except ImportError:
            return None
    lib = ct.CDLL(str(so))
    ptr = ct.c_void_p
    lib.rowsum.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_long, ct.c_long, ct.c_long, ptr]
    lib.rowsum.restype = None
    lib.widen.argtypes = [ptr, ct.c_long, ptr]
    lib.widen.restype = None
    lib.together.argtypes = [ptr, ptr, ct.c_long, ptr, ptr, ct.c_int, ct.c_long, ct.c_int, ct.c_int, ptr]
    lib.together.restype = None
    lib.top_and_sum.argtypes = [ptr, ct.c_long, ct.POINTER(ct.c_double)]
    lib.top_and_sum.restype = ct.c_float
    lib.atleast.argtypes = [ptr, ct.c_long, ct.c_float]
    lib.atleast.restype = ct.c_long
    return lib


FAST = _load_fast()


def table(slot):
    if slot is None:
        return None
    w = np.full(24, 0.0)
    for c, v in slot.items():
        c = {'Ϲ': 'Σ', 'ϲ': 'Σ'}.get(c, c)
        if c in IX:
            w[IX[c]] = v
    if w.sum() <= 0 or ((w > 0).sum() >= 20 and w.max() / w[w > 0].min() < 1.5):
        return None
    return np.r_[np.log2(0.97 * w / w.max() + 0.03), -3.0].astype('f4')


def _pack_variants(V):
    nv = len(V)
    ns = max((len(v) for v in V), default=0)
    if nv == 0 or ns == 0 or ns > 64:
        return None
    T = np.zeros((nv, ns, 32), dtype=np.float32)
    has = np.zeros((nv, ns), dtype=np.uint8)
    ln = np.zeros(nv, dtype=np.int32)
    for vi, v in enumerate(V):
        ln[vi] = len(v)
        for i, q in enumerate(v):
            tab = table(q)
            if tab is not None:
                T[vi, i, :25] = tab
                T[vi, i, 25:] = -3.0
                has[vi, i] = 1
    return T, has, ln, nv, ns


class Scorer:

    def row(s, V, t):
        n = len(t)
        if FAST is not None and n > 0:
            packed = _pack_variants(V)
            if packed is not None:
                T, has, ln, nv, ns = packed
                u = np.ascontiguousarray(t, dtype=np.uint8)
                a = np.empty(n, dtype=np.float32)
                FAST.rowsum(T.ctypes.data, has.ctypes.data, ln.ctypes.data, nv, ns,
                            u.ctypes.data, n, 0, n, a.ctypes.data)
                return a
        b = None
        for v in V:
            a = np.zeros(n, 'f4')
            for i, q in enumerate(v):
                T = table(q)
                if T is None:
                    continue
                if i >= n:
                    a -= 9
                    continue
                a[:n - i] += T[t[i:]]
                a[n - i:] -= 9
            b = a if b is None else np.maximum(b, a)
        return b

    def group(s, g, t):
        """Each row gives its variants, horizontal position in mm and line number."""
        V0, x0, l0 = g[0]
        a = s.row(V0, t)
        n = len(a)
        if len(g) == 1:
            return a
        if FAST is not None and n > 0:
            nr = len(g) - 1
            B_arr = np.empty((nr, n), dtype=np.float32)
            ks = np.empty(nr, dtype=np.int64)
            dxs = np.empty(nr, dtype=np.int64)
            for idx, (V, x, l) in enumerate(g[1:]):
                raw = np.ascontiguousarray(s.row(V, t), dtype=np.float32)
                FAST.widen(raw.ctypes.data, n, B_arr[idx].ctypes.data)
                ks[idx] = int(l - l0)
                dxs[idx] = int(round((x - x0) / MM))
            a_c = np.ascontiguousarray(a, dtype=np.float32)
            best = np.empty(n, dtype=np.float32)
            FAST.together(a_c.ctypes.data, B_arr.ctypes.data, n, ks.ctypes.data, dxs.ctypes.data,
                          nr, n, LMIN, LMAX, best.ctypes.data)
            return best
        from scipy.ndimage import maximum_filter1d
        B = [(maximum_filter1d(s.row(V, t), 5, mode='constant', cval=-50), l - l0, round((x - x0) / MM)) for V, x, l in g[1:]]
        best = np.full(n, -99.0, 'f4')
        for L in range(LMIN, LMAX + 1):
            c = a.copy()
            for b, k, dx in B:
                h = k * L + dx
                if abs(h) >= n:
                    c[:] = -99
                    continue
                if h >= 0:
                    c[:n - h] += b[h:]
                    c[n - h:] = -99
                else:
                    c[-h:] += b[:h]
                    c[:-h] = -99
            np.maximum(best, c, out=best)
        return best


def shuffled(g, rng):
    o = []
    for V, x, l in g:
        p = list(range(max(map(len, V))))
        rng.shuffle(p)
        o.append(([[v[j] for j in p if j < len(v)] for v in V], x, l))
    return o


def truth(g, t, rng):
    """Draw a synthetic positive control using an observed passage and the input weights."""
    for _attempt in range(2000):
        a = rng.randrange(len(t) - 400)
        L = rng.randint(LMIN + 2, LMAX - 4)
        h = []
        ok = True
        miss = 0
        for V, x, l in g:
            v = V[0]
            p = a + (l - g[0][2]) * L + round((x - g[0][1]) / MM)
            z = []
            if p < 0 or p + len(v) > len(t):
                ok = False
                break
            for i, q in enumerate(v):
                c = t[p + i]
                miss += c >= 24
                if not q or table(q) is None or c >= 24:
                    z.append(q)
                    continue
                k = sorted(q, key=lambda c: -q[c])
                w = np.array([q[c] for c in k])
                j = rng.choices(range(len(k)), w)[0]
                m = {'Ϲ': 'Σ'}
                tr = AB[c]
                e = dict(q)
                u = {m.get(a_, a_): b_ for a_, b_ in e.items()}
                top = m.get(k[j], k[j])
                u[top], u[tr] = (u.get(tr, 0), u[top])
                z.append({a_: b_ for a_, b_ in u.items() if b_ > 0})
            h.append(([z], x, l))
        if ok and miss <= 0.3 * sum((len(V[0]) for V, _, _ in g)):
            return (a, h)
    raise ValueError('Too few usable papyrus passages for the positive controls')
