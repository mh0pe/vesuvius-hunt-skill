"""Verify shared fast_search.c SHA-256 parity and C99 kernel numerical correctness."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FAST_C = ROOT / "language" / "fast_search.c"


def test_fast_search_sha256_matches_verda_offload():
    peer = next(
        (
            ROOT.parent / name / "native" / "fast_search.c"
            for name in ("vesuvius-accelerators", "verda-offload")
            if (ROOT.parent / name / "native" / "fast_search.c").exists()
        ),
        None,
    )
    if peer is None:
        pytest.skip("vesuvius-accelerators sibling fork not present")
    assert hashlib.sha256(FAST_C.read_bytes()).digest() == hashlib.sha256(peer.read_bytes()).digest()


def test_fast_search_c_kernels_match_reference(tmp_path):
    so = tmp_path / "libfast_search.so"
    subprocess.run(
        ["cc", "-O3", "-std=c99", "-fPIC", "-shared", str(FAST_C), "-o", str(so), "-lm"],
        check=True,
    )
    lib = ct.CDLL(str(so))
    ptr = ct.c_void_p
    lib.rowsum.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_long, ct.c_long, ct.c_long, ptr]
    lib.widen.argtypes = [ptr, ct.c_long, ptr]
    lib.top_and_sum.argtypes = [ptr, ct.c_long, ct.POINTER(ct.c_double)]
    lib.top_and_sum.restype = ct.c_float
    lib.atleast.argtypes = [ptr, ct.c_long, ct.c_float]
    lib.atleast.restype = ct.c_long

    rng = np.random.default_rng(31)
    arr = rng.normal(0.0, 2.0, size=128).astype(np.float32)
    widened = np.empty_like(arr)
    lib.widen(arr.ctypes.data, len(arr), widened.ctypes.data)
    ref_w = np.array([arr[max(0, i - 2):min(len(arr), i + 3)].max() for i in range(len(arr))], dtype=np.float32)
    np.testing.assert_array_equal(widened, ref_w)

    cnt = lib.atleast(arr.ctypes.data, len(arr), ct.c_float(0.5))
    assert cnt == int((arr >= 0.5).sum())

    acc = ct.c_double(0.0)
    top = lib.top_and_sum(arr.ctypes.data, len(arr), ct.byref(acc))
    assert np.isclose(top, float(arr.max()), rtol=0, atol=1e-6)
    assert np.isclose(acc.value, float(np.exp2(arr.astype(np.float64)).sum()), rtol=1e-6)

    T = rng.normal(0.0, 1.0, size=(2, 4, 32)).astype(np.float32)
    has = np.ones((2, 4), dtype=np.uint8)
    ln = np.array([4, 4], dtype=np.int32)
    u = rng.integers(0, 25, size=24, dtype=np.uint8)
    out = np.empty(16, dtype=np.float32)
    lib.rowsum(T.ctypes.data, has.ctypes.data, ln.ctypes.data, 2, 4, u.ctypes.data, 24, 0, 16, out.ctypes.data)
    ref_r = np.maximum(
        sum(T[0, i, u[np.arange(16) + i]] for i in range(4)),
        sum(T[1, i, u[np.arange(16) + i]] for i in range(4)),
    )
    np.testing.assert_allclose(out, ref_r, rtol=1e-6, atol=1e-6)
