"""Chunk and rectangular access to a scoped Zarr volume."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from public_ct import ScopedVolume


class Z(ScopedVolume):
    def __init__(self, alias, level_offset=0):
        super().__init__(alias, level_offset)
        if len(set(self.chunks)) != 1:
            raise ValueError("Fibre checks expect cubic chunks")
        self.c = self.chunks[0]
        self.sh = self.shape

    def box(self, lo, hi, pool, out=None):
        lo, hi = np.array(lo), np.array(hi)
        if np.any(lo < 0) or np.any(hi > self.shape) or np.any(hi <= lo):
            raise ValueError("Requested CT box outside volume")
        n = hi - lo
        dst = np.empty(tuple(n), 'u1') if out is None else out
        if dst.shape != tuple(n):
            raise ValueError("Mismatched CT box shape")
        c = self.c
        ranges = (range(a // c, (b - 1) // c + 1) for a, b in zip(lo, hi))
        keys = [self.authorize(k) for k in product(*ranges)]

        def put(k):
            p = np.array(k) * c - lo
            start, stop = np.maximum(0, p), np.minimum(n, p + c)
            dest = tuple(map(slice, start, stop))
            src = tuple(map(slice, start - p, stop - p))
            dst[dest] = self.chunk(k)[src]

        list(pool.map(put, keys))
        return dst
