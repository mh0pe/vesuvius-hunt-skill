# Does a traced surface stay on ONE layer of papyrus inside a window? Follows the layers in the raw scan, straightened along the surface.
# A node is one run of papyrus with air on both sides at one place (row, column); neighbours are tied if their runs overlap by at least 60% of the thicker one, so two layers pressed together tie nothing.
# "jump": the surface lies on layer A in one part and on layer B in another, and A and B lie one above the other somewhere in the window.
import numpy as np, numba as nb, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_ct import ScopedVolume
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor as TP
D = np.arange(-34, 34.01, 1.).astype('f4'); K = 8
class Scan(ScopedVolume):
    def box(self, points, pad, pool):
        """Load full chunk coverage of each local sampling neighbourhood."""
        from itertools import product
        if not len(points):
            raise ValueError("No supported positions in this window")
        if np.any(points - pad < 0) or np.any(points + pad >= self.shape):
            raise ValueError("CT context extends outside the volume")
        size = np.array(self.chunks)
        low = np.floor((points - pad) / size).astype(int)
        high = np.floor((points + pad) / size).astype(int)
        boxes = np.unique(np.column_stack((low, high)), axis=0)
        keys = set()
        for bounds in boxes:
            axes = [range(a, b + 1) for a, b in zip(bounds[:3], bounds[3:])]
            keys.update(self.authorize(key) for key in product(*axes))
        keys = sorted(keys)
        origin = low.min(axis=0)
        buffer = np.zeros((high.max(axis=0) + 1 - origin) * size, dtype="u1")
        for k, data in zip(keys, pool.map(self.chunk, keys)):
            a = (np.array(k) - origin) * size
            buffer[tuple(map(slice, a, a + size))] = data
        return buffer, origin * size, len(keys)


def smooth(V, sg=1.5):
    ok = np.isfinite(V[..., 0]); w = ndi.gaussian_filter(ok.astype('f4'), sg); S = np.stack([ndi.gaussian_filter(np.where(ok, V[..., i], 0), sg) for i in range(3)], -1) / np.maximum(w, 1e-3)[..., None]; S[~ok] = np.nan; return S
def normals(S):
    a, b = np.gradient(S, axis=0), np.gradient(S, axis=1); n = np.cross(a, b); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
def block(A, off, S, N, F=4):   # straightened scan: rows and columns every 1/F step, depth -34..34 voxels
    R, C = S.shape[:2]; r = np.arange(0, R - 1 + 1e-6, 1 / F); c = np.arange(0, C - 1 + 1e-6, 1 / F); g = np.meshgrid(r, c, indexing='ij'); P = np.stack([ndi.map_coordinates(S[..., i], g, order=1) for i in range(3)], -1); n = np.stack([ndi.map_coordinates(N[..., i], g, order=1) for i in range(3)], -1); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6); return sample(A, (P - off).astype('f4'), n.astype('f4'), D)
@nb.njit(parallel=True, cache=True, fastmath=True)
def sample(A, P, n, D):
    R, C = P.shape[:2]; O = np.zeros((R, C, len(D)), 'f4'); sz, sy, sx = A.shape
    for r in nb.prange(R):
        for c in range(C):
            for k in range(len(D)):
                z = P[r, c, 0] + n[r, c, 0] * D[k]; y = P[r, c, 1] + n[r, c, 1] * D[k]; x = P[r, c, 2] + n[r, c, 2] * D[k]
                i, j, l = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
                if i < 0 or j < 0 or l < 0 or i > sz - 2 or j > sy - 2 or l > sx - 2: continue
                a, b, d = z - i, y - j, x - l
                O[r, c, k] = (1 - a) * ((1 - b) * ((1 - d) * A[i, j, l] + d * A[i, j, l + 1]) + b * ((1 - d) * A[i, j + 1, l] + d * A[i, j + 1, l + 1])) + a * ((1 - b) * ((1 - d) * A[i + 1, j, l] + d * A[i + 1, j, l + 1]) + b * ((1 - d) * A[i + 1, j + 1, l] + d * A[i + 1, j + 1, l + 1]))
    return O
@nb.njit(cache=True)
def find(p, i):
    while p[i] != i: p[i] = p[p[i]]; i = p[i]
    return i
@nb.njit(parallel=True, cache=True)
def runs(M, small):
    R, C, Dn = M.shape; U = np.full((R, C, K, 2), -1, np.int16)
    for r in nb.prange(R):
        for c in range(C):
            k = 0; d = 0
            while d < Dn and k < K:
                if M[r, c, d]:
                    e = d
                    while e + 1 < Dn and M[r, c, e + 1]: e += 1
                    if e - d + 1 > small and d > 0 and e < Dn - 1: U[r, c, k, 0] = d; U[r, c, k, 1] = e; k += 1
                    d = e + 1
                else: d += 1
    return U
@nb.njit(cache=True)
def tie(U, thick, part):
    R, C, KK, _ = U.shape; p = np.arange(R * C * KK);
    for r in range(R):
        for c in range(C):
            for a in range(KK):
                s, e = U[r, c, a, 0], U[r, c, a, 1]
                if s < 0: break
                if e - s + 1 > thick: continue
                for dr, dc in ((0, 1), (1, 0)):
                    if r + dr >= R or c + dc >= C: continue
                    for b in range(KK):
                        s2, e2 = U[r + dr, c + dc, b, 0], U[r + dr, c + dc, b, 1]
                        if s2 < 0: break
                        if e2 - s2 + 1 > thick: continue
                        if min(e, e2) - max(s, s2) + 1 >= part * max(e - s + 1, e2 - s2 + 1):
                            i, j = find(p, (r * C + c) * KK + a), find(p, ((r + dr) * C + c + dc) * KK + b)
                            if i != j: p[max(i, j)] = min(i, j)
    for i in range(len(p)): p[i] = find(p, i)
    return p
def otsu(x):
    h = np.histogram(x, 256, (0, 256))[0].astype(float); w = h.cumsum(); m = (h * np.arange(256)).cumsum(); b = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1); return int(b.argmax())
def judge(BL, thr=None, thick=16, small=3, tol=4, part=.6, start=3, least=.03):
    G = ndi.gaussian_filter(BL, (.8, .7, .5)); t = thr or .85 * otsu(G[::3, ::3]); U = runs(G > t, small); R, C = U.shape[:2]; p = tie(U, thick, part).reshape(R, C, K); s, e = U[..., 0], U[..., 1]; have = (s >= 0) & (e - s + 1 <= thick); mid = int(np.flatnonzero(D == start)[0]); q = np.where(s >= 0, np.maximum(0, np.maximum(s - mid, mid - e)), 99); i = q.argmin(-1); ii = np.take_along_axis; near = ii(q, i[..., None], -1)[..., 0] <= tol; near &= ii(have, i[..., None], -1)[..., 0]
    L = np.where(near, ii(p, i[..., None], -1)[..., 0], -1); v, n = np.unique(L[L >= 0], return_counts=True); o = n.argsort()[::-1]; v, n = v[o], n[o]; out = {'thr': round(float(t), 1), 'lone': round(float(near.mean()), 3), 'main': 0., 'parts': [], 'jumps': [], 'verdict': 'nothing to follow'}
    if not len(v): return out, L, U, p
    f = n / (R * C); out['main'] = round(float(f[0]), 3); out['parts'] = [round(float(x), 3) for x in f[:5]]; lab = np.where(have, p, -1); at = lambda l: (lab == l)
    m0 = at(v[0]); out['main twice'] = round(float((m0.sum(-1) > 1).mean()), 3); cols = np.flatnonzero((L == v[0]).any(0)); rows = np.flatnonzero((L == v[0]).any(1)); out['main spans'] = [round(float((cols[-1] - cols[0] + 1) / C), 2), round(float((rows[-1] - rows[0] + 1) / R), 2)]
    big = [(v[k], f[k]) for k in range(min(len(v), 6)) if f[k] >= least]
    for a in range(len(big)):
        for b in range(a + 1, len(big)):
            A_, B_ = at(big[a][0]), at(big[b][0]); both = A_.any(-1) & B_.any(-1); k = int(both.sum())
            if k >= 150: da = np.where(A_, (s + e) / 2., np.nan); db = np.where(B_, (s + e) / 2., np.nan); d = np.nanmean(db[both], -1) - np.nanmean(da[both], -1); out['jumps'].append([round(float(big[a][1]), 3), round(float(big[b][1]), 3), k, round(float(np.median(d)), 1)])
    out['verdict'] = 'jump' if out['jumps'] else 'one layer' if f[0] >= .5 and out['main spans'][0] >= .95 and (len(f) < 2 or f[1] < least) else 'open'; return out, L, U, p
def led(S, N, by, mid, width):   # the same surface led over by `by` voxels between two columns: a built-in jump
    c = np.arange(S.shape[1]); return S + N * (by * np.clip((c - (mid - width / 2)) / width, 0, 1))[None, :, None]
@nb.njit(cache=True)
def tie_near(s, e, near, part):
    R, C = s.shape; p = np.arange(R * C)
    for r in range(R):
        for c in range(C):
            if not near[r, c]: continue
            for dr, dc in ((0, 1), (1, 0)):
                a, b = r + dr, c + dc
                if a >= R or b >= C or not near[a, b]: continue
                if min(e[r, c], e[a, b]) - max(s[r, c], s[a, b]) + 1 >= part * max(e[r, c] - s[r, c] + 1, e[a, b] - s[a, b] + 1):
                    i, j = find(p, r * C + c), find(p, a * C + b)
                    if i != j: p[max(i, j)] = min(i, j)
    for i in range(len(p)): p[i] = find(p, i)
    return p
def alone(BL, thr=None, thick=18, small=3, tol=4, part=.55, start=3):   # only the run AT the surface is followed: areas over which one lone layer runs on under the surface
    G = ndi.gaussian_filter(BL, (.8, .7, .5)); t = thr or .85 * otsu(G[::3, ::3]); U = runs(G > t, small); R, C = U.shape[:2]; mid = int(np.flatnonzero(D == start)[0]); s, e = U[..., 0], U[..., 1]; q = np.where(s >= 0, np.maximum(0, np.maximum(s - mid, mid - e)), 99); i = q.argmin(-1)[..., None]; g = lambda x: np.take_along_axis(x, i, -1)[..., 0]; s1, e1 = g(s).astype('i4'), g(e).astype('i4'); near = (g(q) <= tol) & (e1 - s1 + 1 <= thick); L = np.where(near, tie_near(s1, e1, near, part).reshape(R, C), -1); v, n = np.unique(L[L >= 0], return_counts=True); o = n.argsort()[::-1]; v, n = v[o], n[o]
    if not len(v): return dict(lone=0., main=0., second=0., spans=0., verdict='nothing'), L, s1, e1
    m = L == v[0]; cols = np.flatnonzero(m.any(0)); f = n / near.sum(); a = dict(lone=round(float(near.mean()), 3), main=round(float(f[0]), 3), second=round(float(f[1]) if len(f) > 1 else 0., 3), spans=round(float((cols[-1] - cols[0] + 1) / C), 2)); a['verdict'] = 'one layer' if f[0] >= .9 and a['spans'] >= .95 else 'broken'; return a, L, s1, e1
@nb.njit(cache=True)
def grow(U, L, lab, s1, e1, thick, part, far):   # the layer of area `lab` followed on beyond the surface, step by step: at most one run a place; where two runs would fit, none
    R, C, KK, _ = U.shape; A = np.full((R, C, 2), -1, np.int32); dist = np.full((R, C), -1, np.int32); Q = np.empty((R * C, 2), np.int32); h = t = 0
    for r in range(R):
        for c in range(C):
            if L[r, c] == lab: A[r, c, 0] = s1[r, c]; A[r, c, 1] = e1[r, c]; dist[r, c] = 0; Q[t, 0] = r; Q[t, 1] = c; t += 1
    while h < t:
        r, c = Q[h, 0], Q[h, 1]; h += 1
        if dist[r, c] >= far: continue
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            a, b = r + dr, c + dc
            if a < 0 or b < 0 or a >= R or b >= C or dist[a, b] >= 0: continue
            w = -1; m = 0
            for k in range(KK):
                s, e = U[a, b, k, 0], U[a, b, k, 1]
                if s < 0: break
                o = min(e, A[r, c, 1]) - max(s, A[r, c, 0]) + 1
                if o > 0:
                    m += 1
                    if e - s + 1 <= thick and o >= part * max(e - s + 1, A[r, c, 1] - A[r, c, 0] + 1): w = k
            if m == 1 and w >= 0: A[a, b, 0] = U[a, b, w, 0]; A[a, b, 1] = U[a, b, w, 1]; dist[a, b] = dist[r, c] + 1; Q[t, 0] = a; Q[t, 1] = b; t += 1
    return A
def switch(BL, L, s1, e1, thr=None, thick=16, part=.7, far=90, least=.04):   # two areas under the surface: does the layer of one run on ABOVE or BELOW the other, both ways round?
    G = ndi.gaussian_filter(BL, (.8, .7, .5)); t = thr or .85 * otsu(G[::3, ::3]); U = runs(G > t, 3); v, n = np.unique(L[L >= 0], return_counts=True); o = n.argsort()[::-1][:5]; big = [int(x) for x, k in zip(v[o], n[o]) if k >= least * L.size]; Gr = {l: grow(U, L, l, s1, e1, thick, part, far) for l in big}; mid = (s1 + e1) / 2.; out = []
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            r = []
            for a, b in ((big[i], big[j]), (big[j], big[i])): g = Gr[a]; k = (L == b) & (g[..., 0] >= 0); d = (g[k].mean(-1) - mid[k]); r.append((int(k.sum()), float((np.abs(d) <= 3).mean()) if len(d) else 0., float((d >= 7).mean()) if len(d) else 0., float((d <= -7).mean()) if len(d) else 0.))
            (n1, q1, u1, w1), (n2, q2, u2, w2) = r; N_ = n1 + n2; same = (q1 * n1 + q2 * n2) / max(N_, 1); up = min(u1, w2); dn = min(w1, u2); kind = 'too little' if min(n1, n2) < 60 else 'jump' if max(up, dn) >= .6 else 'same layer' if same >= .6 else 'unclear'; out.append([round(float((L == big[i]).mean()), 2), round(float((L == big[j]).mean()), 2), kind, n1, n2, round(same, 2), round(max(up, dn), 2)])
    return out
