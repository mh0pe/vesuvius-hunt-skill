"""B2 adapter reference inference for centered 64 by 64 grayscale crops.

Dependencies: numpy and safetensors. No training data or online access is needed.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from safetensors.numpy import load_file, save_file

LABELS = tuple("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ") + ("blank",)
ROOT = Path(__file__).resolve().parent
BASE = ROOT / "base"


def _checked(root, path, expected):
    f = (root / path).resolve()
    if not f.is_relative_to(root):
        raise ValueError("Unexpected path in manifest")
    if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return f


def load_weights(fold, seed, root=BASE):
    """Read one complete network in its original FP16 precision."""
    root = Path(root).resolve()
    meta = json.loads((root / "training_manifest.json").read_text())
    files = [c for c in meta["checkpoints"] if c["fold"] == fold and c["seed"] == seed]
    if len(files) != 1:
        raise ValueError("Use a fold from 0 to 3 and seed 21 + fold or 31 + fold")
    item = files[0]
    index = json.loads(_checked(root, item["index"], item["index_sha256"]).read_text())
    weights = {}
    for shard in item["shards"]:
        path = _checked(root, shard["file"], shard["sha256"])
        tensors = load_file(str(path))
        if weights.keys() & tensors.keys() or any(index["weight_map"][k] != path.name for k in tensors):
            raise ValueError("Inconsistent shard inventory")
        weights.update(tensors)
    if weights.keys() != index["weight_map"].keys():
        raise ValueError("Incomplete shard set")
    for name, split in index.get("split_tensors", {}).items():
        chunks = [weights.pop(key) for key in split["pieces"]]
        weights[name] = np.concatenate(chunks, axis=split["axis"])
    if len(weights) != 56 or sum(x.size for x in weights.values()) != 4817065:
        raise ValueError("Checkpoint shape mismatch")
    digest = hashlib.sha256()
    for key in sorted(weights):
        digest.update(weights[key].astype("<f2", copy=False).tobytes(order="C"))
    if digest.hexdigest() != item["fp16_payload_sha256"]:
        raise ValueError("Reconstructed weights differ from the archived checkpoint")
    return weights


def consolidate(fold, seed, output, root=BASE):
    """Save one conventional Safetensors file from the Hub shards."""
    if Path(output).exists():
        raise FileExistsError(output)
    save_file(load_weights(fold, seed, root), str(output),
              metadata={"format": "numpy", "model": "B2", "precision": "fp16",
                        "fold": str(fold), "seed": str(seed), "layout": "HWIO"})


def _conv(x, kernel, stride=1):
    # NHWC input, HWIO kernels and JAX SAME padding.
    k = kernel.shape[0]
    total = max((int(np.ceil(x.shape[1] / stride)) - 1) * stride + k - x.shape[1], 0)
    a, b = total // 2, total - total // 2
    padded = np.pad(x, ((0, 0), (a, b), (a, b), (0, 0)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(1, 2))
    patches = patches[:, ::stride, ::stride].transpose(0, 1, 2, 4, 5, 3)
    return (patches.reshape(-1, k * k * x.shape[-1]) @ kernel.reshape(-1, kernel.shape[-1])).reshape(
        *patches.shape[:3], kernel.shape[-1])


def _norm(x, gain, bias):
    axes = (1, 2, 3)
    centered = x - x.mean(axes, keepdims=True)
    return centered / np.sqrt((centered ** 2).mean(axes, keepdims=True) + 1e-5) * gain + bias


def _features(weights, crops):
    p = {k: v.astype(np.float32, copy=False) for k, v in weights.items()}
    x = np.asarray(crops, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (64, 64) or not len(x):
        raise ValueError("Expected one or more 64 by 64 crops")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Expected finite values in [0,1]")
    x = _conv((x[..., None] - 0.25) * 3, p["stem"], stride=2)
    for i in range(8):
        prefix = f"blocks.{i}."
        block = {k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)}
        h = x if i == 0 else _norm(x, block["ga"], block["ba"])
        residual = _conv(x, block["s"]) if "s" in block else x
        h = _conv(np.maximum(h, 0), block["a"])
        h = _norm(h, block["gb"], block["bb"])
        x = residual + _conv(np.maximum(h, 0), block["b"])
        if i in (1, 3):
            n, height, width, channels = x.shape
            x = x.reshape(n, height//2, 2, width//2, 2, channels).max((2, 4))
    cuts = (0, 3, 5, 8)
    features = [x.mean((1, 2))]
    for i in range(3):
        for j in range(3):
            features.append(x[:, cuts[i]:cuts[i+1], cuts[j]:cuts[j+1]].max((1, 2)))
    hidden = np.maximum(np.concatenate(features, -1), 0)
    hidden = np.maximum(hidden @ p["w1"] + p["b1"], 0)
    logits = hidden @ p["w2"] + p["b2"]
    return hidden, logits


def _softmax(z):
    probs = np.exp(z - z.max(axis=-1, keepdims=True))
    return probs / probs.sum(axis=-1, keepdims=True)


def predict(weights, crops):
    """Return stock N by 25 probabilities for upright crops of shape (N,64,64) in [0,1]."""
    return _softmax(_features(weights, crops)[1])


def _adapter_output(p, hidden, logits):
    from math import erf
    x = hidden - hidden.mean(axis=1, keepdims=True)
    x = x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-5)
    x = x * p["residual.0.weight"] + p["residual.0.bias"]
    x = x @ p["residual.2.weight"].T + p["residual.2.bias"]
    x = 0.5 * x * (1 + np.vectorize(erf, otypes=[np.float32])(x / np.float32(2**0.5)))
    r = x @ p["residual.5.weight"].T + p["residual.5.bias"]
    scaled = logits * p["scale"].clip(0.35, 1.3)[None, :, None]
    return _softmax(scaled + r.reshape(-1, 2, 25)).mean(axis=1)


class AdapterReader:
    """Compare one B2 fold with the optional three-seed residual ensemble.

    The archival routing is 172 to fold 0 and 343 to fold 3. Use a single fold
    for manuscript work. The classifier makes no judgment about ink or geometry.
    """
    def __init__(self, fold, recipe="pair", root=ROOT):
        if fold not in (0, 3) or recipe not in ("pair", "single"):
            raise ValueError("Choose fold 0 or 3 and recipe 'pair' or 'single'")
        self.fold, self.recipe = fold, recipe
        root = Path(root).resolve()
        data = json.loads(_checked(root, "training_manifest.json", "763b18983693e5a60fdd7eaa98f73a5dfb3e65f229eb77d933cbdcf216c2c438").read_text())
        base = (root / "base").resolve()
        _checked(base, "training_manifest.json", "dee02962ddc79cf44ad6d0fc3142fc809bac2db1a06ed77fb0f4894fbe7dbaba")
        self.base = [load_weights(fold, seed + fold, base) for seed in (21, 31)]

        def read(c):
            return load_file(str(_checked(root, c["file"], c["sha256"])))

        records = [x for x in data["checkpoints"] if x["fold"] == fold and x["recipe"] == recipe]
        if sorted(x["seed_label"] for x in records) != [29605, 29705, 29805]:
            raise ValueError("Missing or duplicated adapter seed")
        self.heads = [read(x) for x in records]
        entry, = [x for x in data["orientation"]["checkpoints"] if x["fold"] == fold]
        self.orientation_head = read(entry)
        if int(self.orientation_head["fold"]) != fold:
            raise ValueError("Orientation fold mismatch")

    def probabilities(self, crops):
        """Return (stock, adapted), two arrays of shape (N, 25) including blank."""
        feats = [_features(w, crops) for w in self.base]
        hidden = np.concatenate([h for h, _ in feats], axis=1)
        logits = np.stack([z for _, z in feats], axis=1)
        stock = _softmax(logits).mean(axis=1)
        scores = [_adapter_output(head, hidden, logits) for head in self.heads]
        return stock, np.mean(scores, axis=0)

    def orientation(self, stock):
        """Estimate original vs reflected presentation on the photo task only."""
        p = _validate_probs(stock).astype(np.float64)
        h = self.orientation_head
        x = np.concatenate([np.log(np.maximum(p, 1e-6)), p], axis=-1)
        z = ((x - h["mu"]) / h["sd"] * h["w"]).sum(axis=-1) + h["bias"]
        return np.exp(-np.logaddexp(0, -z))

    def review(self, stock, paired):
        """Optional diagnostic on aligned [site,map,depth,view,class] probabilities.

        Map order is a frozen mixture, V3, V4 and V5. Views are front,
        horizontal reflection and opposite face. This does not generate maps.
        No geometry or repeatability checks are performed.
        """
        if self.recipe != "pair":
            raise ValueError("Review requires the paired ensemble")
        p, q = _validate_probs(stock), _validate_probs(paired)
        if (p.shape != q.shape or p.ndim != 5 or p.shape[1] != 4 or
                p.shape[2] not in (3, 5) or p.shape[3:] != (3, 25)):
            raise ValueError("Expected aligned [sites,4,3 or 5,3,25] arrays")

        def calls(a):
            m = a.mean(axis=2)
            t, v = m.argmax(-1), m.max(-1)
            agree = (a.argmax(-1) == t[:, :, None, :]).sum(2) >= 3
            ok = (t != 24) & (v >= .5) & (v >= 2*np.partition(m, -2, axis=-1)[..., -2]) & agree
            return np.where(ok, t, -1)

        t, v = p.argmax(-1), p.max(-1)
        use = (t < 24) & (v >= .4) & (v < .5) & (t == q.argmax(-1)) & (q.max(-1) >= .9)
        base = calls(p)
        candidate = calls(np.where(use[..., None], .5*(p+q), p))
        guarded = np.where((base < 0) & (self.orientation(p).mean(2) > .5), candidate, base)
        letter = guarded[:, 0, 0]
        agree = (letter >= 0) & (guarded[:, :, 0] == letter[:, None]).all(1)
        veto = ((guarded[:, :, 1:] == letter[:, None, None]) |
                (base[:, :, 1:] == letter[:, None, None])).any((1, 2))
        return dict(stock=base, paired=calls(q), guarded=guarded, survives_controls=agree & ~veto)


def _validate_probs(a):
    a = np.asarray(a)
    if (a.shape[-1:] != (25,) or not np.isfinite(a).all() or (a < 0).any()
            or not np.allclose(a.sum(axis=-1), 1, atol=2e-5)):
        raise ValueError("Expected probabilities over 25 classes including blank")
    return a
