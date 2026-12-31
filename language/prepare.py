"""Build a local passage index from pinned archives or private JSON Lines."""
import argparse
import gzip
import hashlib
import json
import os
import tarfile
import unicodedata
from pathlib import Path

import numpy as np
from rowsearch import IX

BASE = "503664ddfe9b59b23a15db5db21056869289b016c80d9174ea8c486154bd9a3f"
EXTRA = "3e6b4e93a2188324b599a33276ac49001b5bdf3f65a17c2d3c65229d528e0eb3"
LOOKUP = np.full(65536, 24, dtype="u1")
for c, i in IX.items():
    LOOKUP[ord(c)] = i


def records(path, expected, member):
    """Verify an entire package before reading its compressed text stream."""
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Archive checksum differs from the pinned edition")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:") as archive:
            entry = archive.getmember(member)
            if not entry.isfile():
                raise ValueError("Expected a regular text file")
            with gzip.open(archive.extractfile(entry), "rt", encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)


def packages(base, extra):
    for _, source, _, parts, count in records(base, BASE, "texts.jsonl.gz"):
        if sum(len(words) for _, words in parts) != count:
            raise ValueError("Unexpected token count")
        yield source, (w for _, words in parts for w in words)
    for _, source, _, words, _ in records(extra, EXTRA, "added.jsonl.gz"):
        yield source, words


def documents(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if doc["source"] not in ("papyrus", "general"):
                raise ValueError("Choose papyrus or general for source")
            text = unicodedata.normalize("NFD", doc["text"])
            text = "".join(c for c in text if not unicodedata.combining(c))
            text = text.upper().replace("Ϲ", "Σ")
            yield doc["source"], ["~" if "~" in word else "".join(c for c in word if c in IX)
                                  for word in text.split()]


def check(t, s, p):
    if (t.ndim != 1 or t.dtype != np.uint8 or not t.size or t.max() > 24 or
            p.ndim != 1 or p.dtype != bool or s.shape != (p.size + 1,) or
            s.dtype.kind != "i" or s[0] != 0 or s[-1] != len(t) or
            np.any(s[1:] <= s[:-1]) or np.any(p[1:] & ~p[:-1])):
        raise ValueError("Invalid passage index")
    end = int(s[int(p.sum())])
    if end <= 400 or np.count_nonzero(t[:end] < 24) < 400:
        raise ValueError("Supply at least 400 usable papyrus letters and over 400 indexed positions")
    return t, s, end


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return check(z["t"], z["s"], z["p"])


def prepare(docs, path):
    groups = {True: [], False: []}
    tokens = 0
    for source, words in docs:
        ws = ["~" if "~" in w else w for w in words if w]
        tokens += len(ws)
        encoded = np.frombuffer("".join(ws).encode("utf-16-le"), "<u2")
        if not len(encoded):
            raise ValueError("Empty document")
        groups[source == "papyrus"].append(np.pad(LOOKUP[encoded], (0, 60), constant_values=24))
    if not groups[True]:
        raise ValueError("Missing papyrus documents")
    docs = groups[True] + groups[False]
    t = np.concatenate(docs)
    s = np.cumsum([0] + list(map(len, docs)), dtype=np.int64)
    p = np.arange(len(docs)) < len(groups[True])
    check(t, s, p)
    with path.open("xb") as f:
        np.savez(f, t=t, s=s, p=p)
    print(f"Indexed {len(docs)} documents, {tokens} tokens")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jsonl", type=Path)
    source.add_argument("--base", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if bool(args.base) != bool(args.extra):
        parser.error("Supply both --base and --extra for the pinned edition")
    prepare(documents(args.jsonl) if args.jsonl else packages(args.base, args.extra), args.output)


if __name__ == "__main__":
    main()
