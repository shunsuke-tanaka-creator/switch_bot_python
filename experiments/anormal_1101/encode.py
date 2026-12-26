"""Create an append-only offline MiniLM lookup. Pure text; no IDs, labels or questionnaires."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research.text import local_encoder
from research.text_config import MODEL_ID, MODEL_REVISION

from .common import (
    FINALS,
    PEOPLE,
    PREFIX,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    utc,
    write_json,
)
from .generate import require_lock


def text_map(root, *, finals=False):
    root = Path(root) / "vectors" / VERSION
    vectors = {}
    metadata = []
    for branch in ("prefix", "final") if finals else ("prefix",):
        meta = read_json(root / (branch + ".json"))
        if meta["source"] != dict(model_id=MODEL_ID, revision=MODEL_REVISION):
            raise ValueError("Different model or revision")
        file = root / (branch + ".npz")
        if digest(file) != meta["sha256"]:
            raise ValueError("Damaged text vectors")
        data = load_npz(file)
        vectors.update(zip(data["text"], data["vector"]))
        metadata.append(meta)
    if len({m["identity"] for m in metadata}) != 1:
        raise ValueError("Mixed text encoders")
    return vectors


def batch_encode(enc, words):
    vectors = enc.model.encode(
        words, normalize_embeddings=True, show_progress_bar=False, batch_size=64, convert_to_numpy=True
    )
    mapped = vectors @ enc.projection
    return (mapped / np.maximum(np.linalg.norm(mapped, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def build(root, model, *, finals=False):
    if finals:
        require_lock(root)
    dest = root / "vectors" / VERSION
    dest.mkdir(exist_ok=True, parents=True)
    name = "final" if finals else "prefix"
    file = dest / (name + ".npz")
    meta = dest / (name + ".json")
    source = digest(root / "corpus" / VERSION / (name + ".json"))
    if meta.exists():
        saved = read_json(meta)
        if source != saved["data"] or saved["sha256"] != digest(file):
            raise ValueError("Different source or vector cache")
        return saved
    known = set(text_map(root)) if finals else set()
    words = set()
    for split in FINALS if finals else PREFIX:
        for pid in PEOPLE:
            with np.load(corpus(root, pid, split) / "stream.npz", allow_pickle=False) as z:
                words.update(z["text"].tolist())
    ordered = sorted(words - known - {""}, key=lambda t: (len(t), t))
    enc = local_encoder(model)
    if (
        enc.metadata["source"] != dict(model_id=MODEL_ID, revision=MODEL_REVISION)
        or enc.input_dimension != 384
    ):
        raise ValueError("Use the frozen Discovery MiniLM revision")
    if finals and enc.identity != read_json(dest / "prefix.json")["identity"]:
        raise ValueError("Use the same encoder for all years")
    print("unique new texts", len(ordered), flush=True)
    blocks = []
    start = utc()
    for i in range(0, len(ordered), 1024):
        words = ordered[i : i + 1024]
        temp = dest / "parts" / name / enc.identity / f"{source}-{i}.npz"
        if temp.exists():
            data = load_npz(temp)
            if data["text"].tolist() != words:
                raise ValueError("Incompatible cached strings")
            matrix = data["vector"]
        else:
            matrix = batch_encode(enc, words)
            temp.parent.mkdir(exist_ok=True, parents=True)
            stage = temp.with_suffix(".partial.npz")
            np.savez_compressed(stage, text=words, vector=matrix)
            stage.replace(temp)
        blocks.append(matrix)
        print(f"{i + len(words)} / {len(ordered)} at {utc()}", flush=True)
    result = np.concatenate(blocks) if blocks else np.empty((0, 32), np.float32)
    if not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5):
        raise ValueError("Unexpected sentence norm")
    indices = np.linspace(0, len(result) - 1, min(24, len(result)), dtype=int)
    error = max((np.abs(enc.encode(ordered[j]) - result[j]).max() for j in indices), default=0.0)
    if error > 0.0001:
        raise ValueError("MiniLM projection differs from research.text.LocalEncoder")
    stage = file.with_suffix(".partial.npz")
    np.savez_compressed(stage, text=ordered, vector=result)
    stage.replace(file)
    metadata = dict(
        **enc.metadata,
        sha256=digest(file),
        data=source,
        n=len(ordered),
        reused=len(known),
        start=start,
        stop=utc(),
        n_checked=len(indices),
        max_absolute_error=float(error),
    )
    write_json(meta, metadata, exclusive=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    print(build(args.root, args.model, finals=args.final))
