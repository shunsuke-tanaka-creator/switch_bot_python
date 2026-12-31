"""Run the registered attention interventions after U1 selection, on 2033 H2 only."""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ..common import HERE, digest, read_json, write_json
from ..network import torch_batch
from ..trial import save_predictions
from . import PLAN, trace_stats
from .__main__ import PACKAGE, stage


@contextmanager
def staged():
    if any(k == PACKAGE or k.startswith(PACKAGE + ".") for k in sys.modules):
        raise RuntimeError("Run this check in a fresh process")
    with tempfile.TemporaryDirectory(prefix="read-u1-") as folder:
        stage(Path(folder))
        sys.path.insert(0, folder)
        try:
            dev = importlib.import_module(PACKAGE + ".cohort.development")
            yield dev
        finally:
            sys.path.remove(folder)
            for key in list(sys.modules):
                if key == PACKAGE or key.startswith(PACKAGE + "."):
                    del sys.modules[key]


def signature(root):
    seal = root / "selection.json"
    published = HERE / "reports/sparse_text/selection.json"
    key = read_json(seal)
    if (
        key["version"] != PLAN["version"]
        or not key["complete"]
        or digest(seal) != digest(published)
        or len(key["models"]) != 132
    ):
        raise ValueError("Use the published U1 development selection")
    return key, {
        "version": PLAN["version"],
        "selection": digest(seal),
        "plan": digest(Path(__file__).with_name("TRACE.md")),
        "implementation": digest(Path(__file__)),
    }


def position_stats(weight):
    if weight.ndim != 2 or weight.shape[1] < 2 or weight.min() < 0:
        raise ValueError("Expected attention probabilities on each observed series")
    w = weight.double()
    if not torch.allclose(w.sum(dim=1), torch.ones_like(w[:, 0]), rtol=1e-6, atol=1e-8):
        raise ValueError("Weights are not normalized")
    n = w.shape[1]
    lag = torch.arange(n - 1, -1, -1, dtype=w.dtype, device=w.device)
    mean = (w * lag[None]).sum(dim=1)
    entropy = -torch.xlogy(w, w).sum(dim=1) / np.log(n)
    return torch.stack([mean, w[:, -1], entropy], dim=1)


def remove_correction(net, histories):
    taps = net.read(histories)
    end = torch.stack([h[:, -1] for h in histories], dim=1)
    no_query = torch.stack(
        [
            end[:, i] + pool(z, torch.zeros_like(end[:, i]))
            for i, (pool, z) in enumerate(zip(net.attention, histories, strict=True))
        ],
        dim=1,
    )
    result = [taps]
    for i in range(3):
        modified = taps.clone()
        modified[:, i] = end[:, i]
        result.append(modified)
    return [*result, end, no_query]


@torch.inference_mode()
def compare(net, batch):
    if net.training or getattr(net, "kind", "") not in ("within", "cross"):
        raise ValueError("Expected an attention reader in inference mode")
    x = net.projected(batch["x"], batch["person"], batch["phase"], batch.get("signals"))
    histories = net.histories(net.trajectories(x))
    weights = net.read(histories, weights=True)
    stats = torch.stack([position_stats(w) for w in weights], dim=1)
    all_taps = remove_correction(net, histories)
    prob = torch.stack([net.heads(batch, t)["logits"].sigmoid() for t in all_taps])
    return prob.numpy(), stats.numpy()


def evaluate(engine, bank, record, fingerprint):
    if (
        bank.scope != "dev"
        or record["weights"] != engine.result["sha256"]
        or record["cut"] != engine.cut.tolist()
        or record["case"]["input"]["part"] != "dev"
    ):
        raise ValueError("No change to development observations or calibration allowed")
    net = engine.state.eval()
    pred = []
    stats = []
    positions = bank.positions("dev")
    if positions.shape != (12, 4416):
        raise ValueError("Use the whole 2033 H2 partition only")
    for start in range(0, positions.size, 512):
        batch = torch_batch(bank.input(positions.ravel()[start : start + 512]))
        values, lag = compare(net, batch)
        pred.append(values)
        stats.append(lag)
    probabilities = np.concatenate(pred, axis=1).reshape(6, *positions.shape, 3)
    positions_summary = (
        np.concatenate(stats, axis=0).reshape(*positions.shape, 3, 3).mean(axis=1)
    )
    baseline = fingerprint(probabilities[0])
    if baseline != record["values"]["prob"] or not np.isfinite(probabilities).all():
        raise ValueError("Original development probabilities did not replay exactly")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Invalid experimental probabilities")
    return {
        "flags": np.packbits(probabilities >= engine.cut, axis=2, bitorder="little"),
        "location": positions_summary,
        "probability_hashes": np.asarray(
            [fingerprint(p)["sha256"] for p in probabilities]
        ),
    }


def reference(root, lock, path):
    if digest(path) != lock["frozen_files"][path.relative_to(root).as_posix()]:
        raise ValueError("Unregistered development file")
    return path


def capture(root, out, shard, shards, dev):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard number")
    lock, info = signature(root)
    stamp = dev.study.validate(root)
    if stamp != lock["frozen_files"]["training.json"]:
        raise ValueError("Use the original U1 input bank")
    dest = out / "records"
    dest.mkdir(exist_ok=True, parents=True)
    keys = list(trace_stats.keys())
    models = {tuple(r["key"]): r for r in lock["models"]}
    cache = None
    for key in keys[shard::shards]:
        path = dev.prediction.paths(root / "development/values", key)[0]
        record = read_json(reference(root, lock, path))
        if (
            record["weights"] != models[key]["weights"]
            or record["cut"] != models[key]["cut"]
            or record["case"]["key"] != list(key)
        ):
            raise ValueError("Expected the frozen weights and calibration")
        model = dev.tr.task_name(key)
        npz = dest / (model + ".npz")
        meta = dest / (model + ".json")
        spec = dict(
            info,
            key=list(key),
            predictions=digest(path),
            cut=record["cut"],
            weights=record["weights"],
            baseline=record["values"]["prob"]["sha256"],
        )
        if meta.exists():
            previous = read_json(meta)
            if previous != {"source": spec, "file": digest(npz)}:
                raise ValueError("Different diagnostic already in output")
            continue
        engine = dev.Engine(root, key, stamp)
        if cache is None:
            cache = dev.inputs.Banks(root, engine.windows, "dev")
        raw = evaluate(
            engine, engine.observations(cache), record, dev.prediction.fingerprint
        )
        if npz.exists():
            with np.load(npz, allow_pickle=False) as values:
                for k, v in raw.items():
                    np.testing.assert_array_equal(values[k], v)
        else:
            save_predictions(npz, raw)
        write_json(meta, {"source": spec, "file": digest(npz)}, exclusive=True)
        print(dev.utc(), model, spec["baseline"][:12], flush=True)


def finish(root, out, dev):
    """Do not load development labels before the complete prediction grid exists."""
    lock, info = signature(root)
    files = {}
    for key in trace_stats:
        path = dev.prediction.paths(root / "development/values", key)[0]
        rec = read_json(reference(root, lock, path))
        model = dev.tr.task_name(key)
        npz = out / "records" / (model + ".npz")
        meta = npz.with_suffix(".json")
        source = read_json(meta)
        if source != {
            "source": dict(
                info,
                key=list(key),
                predictions=digest(path),
                cut=rec["cut"],
                weights=rec["weights"],
                baseline=rec["values"]["prob"]["sha256"],
            ),
            "file": digest(npz),
        }:
            raise ValueError("Wrong prediction or selected threshold")
        files[meta.name] = digest(meta)
    if len(files) != 84:
        raise ValueError("Missing attention trials")
    catalog = read_json(dev.prepare.features_dir(root) / "catalog.json")
    truth = dev.targets(root, "dev", catalog)["y"].astype(bool)
    if truth.shape != (12, 4416, 3):
        raise ValueError("Incomplete development truth")
    source = reference(root, lock, root / "development/seeds.csv")
    with source.open(encoding="utf-8", newline="") as f:
        scores = {
            dev.tr.task_name(
                (r["method"], r["view"], r["objective"], int(r["seed"]))
            ): [float(r[k]) for k in trace_stats.METRICS]
            for r in csv.DictReader(f)
            if r["objective"] in ("within", "cross")
        }
    if len(scores) != 84:
        raise ValueError("Expected all development scores")
    path = out / "development.npz"
    packed = np.packbits(truth, axis=1, bitorder="little")
    if not path.exists():
        save_predictions(
            path, {"truth": packed, "people": np.asarray(PLAN["participants"])}
        )
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(packed, z["truth"])
        np.testing.assert_array_equal(PLAN["participants"], z["people"])
    report = dict(
        info, truth=digest(path), files=files, reference=scores, source=digest(source)
    )
    manifest = out / "capture.json"
    if manifest.exists() and read_json(manifest) != report:
        raise ValueError("Conflicting record")
    if not manifest.exists():
        write_json(manifest, report, exclusive=True)
    print("checked", digest(manifest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("step", choices=["infer", "check"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    root, dest = a.study.resolve(), a.output.resolve()
    if root == dest or root in dest.parents or dest in root.parents:
        raise ValueError("Keep diagnostic files separate")
    with staged() as dev:
        if a.step == "infer":
            capture(root, dest, a.shard, a.shards, dev)
        else:
            finish(root, dest, dev)
