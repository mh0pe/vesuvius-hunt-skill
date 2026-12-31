"""Scoped Zarr v2 access. See references/ct.md for local and public modes."""
import json
import math
from operator import index
import os
from pathlib import Path
import re
import urllib.request

import numpy as np


BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in CT metadata or scope")
    return obj


def _external(name):
    value = os.getenv(name)
    if not value or not Path(value).is_absolute():
        raise PermissionError(f"Set {name} to an approved absolute local path outside this checkout")
    path = Path(value).resolve(strict=True)
    if path.is_relative_to(Path(__file__).resolve().parents[1]):
        raise PermissionError(f"Keep {name} outside this checkout")
    return path


def _triple(v, minimum):
    return (isinstance(v, list) and len(v) == 3
            and all(type(t) is int and t >= minimum for t in v))


class ScopedVolume:
    """One alias and level. No automatic fallback or shared disk cache."""

    def __init__(self, alias, level_offset=0):
        remote = os.getenv("HUNT_CT_PUBLIC", "0")
        if remote not in ("0", "1"):
            raise ValueError("Set HUNT_CT_PUBLIC to 0 for local or 1 for scoped public access")
        self.public = remote == "1"
        if self.public and os.getenv("HUNT_CT_ROOT"):
            raise ValueError("Choose either HUNT_CT_ROOT or HUNT_CT_PUBLIC=1")
        manifest = _external("HUNT_CT_MANIFEST")
        if not manifest.is_file():
            raise ValueError("Expected a CT scope JSON file")
        registry = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_object)
        if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", alias):
            raise ValueError("Use a CT manifest alias, such as demo")
        entry = registry.get(alias) if isinstance(registry, dict) else None
        if not isinstance(entry, dict):
            raise PermissionError("Scan alias absent from the approved CT manifest")
        volume = entry.get("volume")
        if not isinstance(volume, str) or not re.fullmatch(
                r"(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*[.]zarr", volume):
            raise ValueError("Expected a relative .zarr directory")
        base, pitch = entry.get("level"), entry.get("um")
        if any(type(n) is not int or n < 0 for n in (base, level_offset)):
            raise ValueError("CT level and offset must be nonnegative integers")
        if type(pitch) not in (int, float) or not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("Supply the base level voxel pitch in micrometres")
        self.um = float(pitch)
        self.level = base + level_offset
        levels = entry.get("chunks")
        scope = levels.get(str(self.level)) if isinstance(levels, dict) else None
        if scope == "all-local" and not self.public:
            self._approved = None
        elif isinstance(scope, list) and scope and all(_triple(c, 0) for c in scope):
            self._approved = frozenset(map(tuple, scope))
        else:
            raise PermissionError("This level requires an explicit list of approved [z,y,x] chunks")
        if self.public:
            if entry.get("public_bucket") is not True or not re.fullmatch(
                    r"[A-Za-z0-9_-]+/volumes/[A-Za-z0-9_-][A-Za-z0-9_.-]*[.]zarr", volume):
                raise PermissionError("Approve an exact public bucket volume in the manifest")
            self._prefix = f"{BUCKET}{volume}/{self.level}/"
        else:
            root = _external("HUNT_CT_ROOT")
            self._directory = root / volume / str(self.level)
            if self._directory.resolve(strict=True) != self._directory or not self._directory.is_dir():
                raise PermissionError("The local CT level must be a directory without symlinks")
        meta = json.loads(self._read(), object_pairs_hook=_object)
        if (meta.get("zarr_format") != 2 or meta.get("order") != "C"
                or meta.get("filters") or not _triple(meta.get("chunks"), 1)
                or not _triple(meta.get("shape"), 1)):
            raise ValueError("Expected an unfiltered C-order Zarr v2 volume with three axes")
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.sep = meta.get("dimension_separator", ".")
        if self.sep not in (".", "/"):
            raise ValueError("Invalid Zarr dimension separator")
        self.dtype = np.dtype(meta["dtype"])
        if self.dtype.kind != "u" or self.dtype.itemsize not in (1, 2):
            raise ValueError("CT samples must be unsigned 8- or 16-bit integers")
        for c in self._approved or ():
            self.authorize(c)
        self._codec = None
        spec = meta["compressor"]
        if spec is not None:
            if not isinstance(spec, dict) or spec.get("id") not in (
                    "blosc", "bz2", "gzip", "lz4", "lzma", "zlib", "zstd"):
                raise ValueError("Unsupported CT compression")
            import numcodecs
            self._codec = numcodecs.get_codec(spec)

    def _read(self, coords=None):
        key = ".zarray" if coords is None else self.sep.join(map(str, self.authorize(coords)))
        if self.public:
            with urllib.request.build_opener(_NoRedirect).open(self._prefix + key, timeout=60) as f:
                return f.read()
        path = self._directory / key
        if path.resolve(strict=True) != path or not path.is_file():
            raise PermissionError("Expected a local CT file without symlinks")
        return path.read_bytes()

    def authorize(self, coords):
        key = tuple(index(x) for x in coords)
        if len(key) != 3 or any(i < 0 or i * width >= size
                                for i, width, size in zip(key, self.chunks, self.shape)):
            raise ValueError("CT chunk outside the declared volume")
        if self._approved is not None and key not in self._approved:
            raise PermissionError("CT footprint extends outside approved whole chunks. Stop this check.")
        return key

    def chunk(self, coords):
        block = self._read(coords)
        data = self._codec.decode(block) if self._codec else block
        raw = np.frombuffer(data, self.dtype).reshape(self.chunks)
        return raw if self.dtype.itemsize == 1 else (raw >> 8).astype("u1")
