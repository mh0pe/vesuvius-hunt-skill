"""Build the original B2 ONNX pairs from pinned, hash-checked FP16 arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kit/ladder/kit"
MODEL = "mh0pe/vesuvius-b2-greek-letter-reader"
REVISION = "ea908da7fd4d47433dee93fef12a8511e1d79372"
MANIFEST = "dee02962ddc79cf44ad6d0fc3142fc809bac2db1a06ed77fb0f4894fbe7dbaba"
HASHES = [
    "c4fb734cdcf4975b1161ab4c7f773cada6f0c3c87e9bda9a29fa6124d28151b3",
    "b00ef40fbe765202fbf95895ec1877c964f9943986558d11e68ae7cf42d10e5e",
    "d61fcda6cfed1059c28f84f1147f4b8ddc968d3fbdbd98fd412ef6724f44d57c",
    "81cef894a547d977e1a31c51c2c1f09b8a25d5a7ce7d46ef964784103d6967d1",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Unexpected content in {path.name}. Check the pinned revision.")
    return path


def unpack(base, item):
    index = json.loads(checked(base / item["index"], item["index_sha256"]).read_text())
    arrays = {}
    for shard in item["shards"]:
        arrays.update(load_file(str(checked(base / shard["file"], shard["sha256"]))))
    for name, recipe in index["split_tensors"].items():
        arrays[name] = np.concatenate([arrays.pop(k) for k in recipe["pieces"]], axis=recipe["axis"])
    payload = hashlib.sha256(b"".join(arrays[k].tobytes() for k in sorted(arrays))).hexdigest()
    if payload != item["fp16_payload_sha256"] or len(arrays) != 56:
        raise ValueError("Original B2 parameter digest mismatch")
    blocks = [{} for _ in range(8)]
    result = {"blocks": blocks}
    for key, value in arrays.items():
        if key.startswith("blocks."):
            _, i, field = key.split(".")
            blocks[int(i)][field] = value
        else:
            result[key] = value
    return result


def build(fold, base, destination):
    from onnx_pair import export
    data = json.loads(checked(base / "training_manifest.json", MANIFEST).read_text())
    by_seed = {c["seed"]: c for c in data["checkpoints"] if c["fold"] == fold}
    models = [unpack(base, by_seed[s + fold]) for s in (21, 31)]
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder) / "pair.onnx"
        export(models, str(tmp))
        checked(tmp, HASHES[fold])
        os.replace(tmp, destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, choices=range(4), action="append", help="Repeat for a subset. Default all four.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--base-dir", type=Path, help="Use a local snapshot of the pinned B2 revision. No network.")
    mode.add_argument("--check", action="store_true", help="Verify installed graphs only. No network.")
    args = p.parse_args()
    folds = sorted(set(args.fold or range(4)))
    pending = []
    for f in folds:
        dest = OUT / f"B2_f{f}.onnx"
        if dest.exists():
            checked(dest, HASHES[f])
            print(f"Fold {f} verified")
        elif args.check:
            raise SystemExit(f"Missing {dest.name}. Run setup_models.py --fold {f} first.")
        else:
            pending.append((f, dest))
    if not pending:
        return
    base = args.base_dir
    if base is None:
        from huggingface_hub import snapshot_download
        mask = [f"checkpoints/B2{letter}_f{f}/*" for f, _ in pending for letter in "ab"]
        base = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["training_manifest.json", *mask]))
    for fold, dest in pending:
        build(fold, base, dest)
        print(f"Fold {fold} rebuilt and verified")


if __name__ == "__main__":
    main()
