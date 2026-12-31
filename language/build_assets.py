"""Build approximate local Greek priors from authorized text, or synthetic test fixtures."""
import argparse
from collections import Counter
import hashlib
import json
import lzma
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile

from prepare import documents
from rowsearch import MM

KIT = Path(__file__).resolve().parents[1] / "kit" / "ladder" / "kit"
sys.path.insert(0, str(KIT))
import lm  # Preserve the module name when serializing lm.LM for the standalone kit.

ASSETS = ("words.pkl", "vocab.pkl", "lm_all.pkl.xz", "wid.json")
MANIFEST = "language-assets.json"


def demo():
    """Generate nonsense tokens with varying lengths, repeated pairs and gaps."""
    rng = random.Random(401)
    for source in ("papyrus", "general"):
        for _ in range(2):
            words = ["".join(rng.choices(lm.LET, k=n)) for n in range(2, 15) for _ in range(4)]
            yield source, ["Ο"] + words + ["~"] + words[:4]


def widths(path):
    if path is None:
        return dict.fromkeys(lm.LET, MM)
    w = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(w, dict) or set(w) != set(lm.LET) or
            any(type(v) not in (int, float) or not 1.2 <= v <= 6.4 for v in w.values())):
        raise ValueError("Give one width from 1.2 to 6.4 mm for each of the 24 Greek capitals")
    return {c: float(w[c]) for c in lm.LET}


def train(docs):
    """Count tokens and train on continuous letters, respecting gaps and document ends."""
    tokens = {"papyrus": Counter(), "general": Counter()}
    per, pairs, texts, weights = {}, Counter(), [], []
    for line, (source, raw) in enumerate(docs, 1):
        words = [w for w in raw if w]
        counts = Counter(w for w in words if w != "~")
        if not counts:
            raise ValueError(f"No usable Greek text in document {line}")
        tokens[source].update(counts)
        if source == "papyrus":
            per[str(line)] = dict(counts)
        for a, b in zip(words, words[1:]):
            if a != "~" and b != "~" and max(len(a), len(b)) <= 5:
                pairs[a, b] += 1
        texts.append("".join(words))
        weights.append(2.0 if source == "papyrus" else 1.0)

    if not any(len(run) >= lm.N for text in texts for run in text.split("~")):
        raise ValueError(f"Include a run of at least {lm.N} Greek letters without a gap")
    vocab = sorted(tokens["papyrus"].keys() | tokens["general"].keys())
    if not any(2 <= len(w) <= 16 for w in vocab):
        raise ValueError("Supply word-separated text with at least one token of 2 to 16 letters")
    # Preserve the field names expected by fitrow.Words. They denote strata, not editions.
    data = dict(herc=dict(tokens["papyrus"]), perseus=dict(tokens["general"]),
                per=per, big={pair: n for pair, n in pairs.items() if n >= 2})
    return data, tuple(vocab), lm.LM(texts, weights), len(texts)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(args):
    out = args.output.expanduser()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in (*ASSETS, MANIFEST):
        if not args.force and os.path.lexists(out / name):
            raise FileExistsError(f"{name} exists. Select another --output or use --force.")
    wid = widths(args.widths)
    data, vocab, model, count = train(demo() if args.demo else documents(args.jsonl))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for name, obj in (("words.pkl", data), ("vocab.pkl", vocab)):
            with (stage / name).open("wb") as f:
                pickle.dump(obj, f, protocol=5)
        with lzma.open(stage / "lm_all.pkl.xz", "wb") as f:
            pickle.dump(model, f, protocol=5)
        write_json(stage / "wid.json", wid)
        write_json(stage / MANIFEST, dict(
            schema=1, mode="demo" if args.demo else "jsonl", approximate=True,
            documents=count, vocabulary=len(vocab), order=model.n,
            widths="supplied" if args.widths else f"uniform {MM} mm",
            sha256={name: digest(stage / name) for name in ASSETS}))
        for name in (*ASSETS, MANIFEST):
            os.replace(stage / name, out / name)
    print("Synthetic test fixtures only." if args.demo else "Approximate local language assets.",
          f"Built from {count} documents. See {out / MANIFEST}")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="synthetic fixtures for testing only")
    source.add_argument("--jsonl", type=Path, help="UTF-8 documents as in language/prepare.py")
    parser.add_argument("--widths", type=Path, help="optional authorized letter widths in mm (JSON)")
    parser.add_argument("--output", type=Path, default=lm.language_dir(),
                        help="defaults to HUNT_LANGUAGE_DIR or kit/ladder/kit")
    parser.add_argument("--force", action="store_true", help="replace existing generated assets")
    args = parser.parse_args()
    if args.demo and args.widths:
        parser.error("Use --jsonl for custom widths")
    try:
        build(args)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
