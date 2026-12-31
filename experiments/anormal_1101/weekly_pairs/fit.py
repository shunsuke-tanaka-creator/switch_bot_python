"""Fine-tune registered r39 models with W1 training-only heads, never using 2034."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .. import reproduce, rhythm, trial
from ..common import (
    HERE,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..metrics import choose_thresholds, summarize
from ..network import NEURAL, losses, mask_current, torch_batch
from ..prepare import features_dir
from ..temporal_fit import recent_context
from ..windows import WindowBank, batch_targets, targets, unpack
from . import pairs

FORMAT = "1101-v1-development-W1"
SEEDS = (37, 73, 127)
EPOCHS, LR = 4, 0.0005
FILES = (
    *trial.TRAINER_FILES,
    "common.py",
    "recipes/r39.json",
    "weekday.py",
    "weekly_pairs/__init__.py",
    "weekly_pairs/PLAN.md",
    "weekly_pairs/pairs.py",
    "weekly_pairs/fit.py",
)
OUTPUTS = {"settings.json", "result.json", "best.pt", "epochs.json", "dev.npz"}


def tasks():
    for seed in SEEDS:
        for method in NEURAL:
            for rule in pairs.RULES:
                yield rule, method, seed


def parent(root, method, seed):
    return trial.experiment_folder(root, "r39", method, seed)


def parents(root):
    for m in (*NEURAL, "weekday"):
        for s in SEEDS if m != "weekday" else (0,):
            base = parent(root, m, s)
            for k in (
                "settings.json",
                "result.json",
                "dev.npz",
                "statistics.npz" if m == "weekday" else "best.pt",
            ):
                yield base / k


def register(root, dest):
    if VERSION != "1101-v1" or root.is_relative_to(dest) or dest.is_relative_to(root):
        raise ValueError("Use separate v1 prefix and W1 destinations")
    reproduce.check_protocol()
    reproduce.check_corpus(root, "prefix")
    data = features_dir(root)
    verify_files(data, read_json(data / "manifest.json")["files"])
    rhythm.verify(root)
    expected = {
        "format": FORMAT,
        "code": source_digest(FILES),
        "prefix": digest(root / "corpus" / VERSION / "prefix.json"),
        "data": digest(data / "manifest.json"),
        "rhythm": digest(rhythm.directory(root) / "manifest.json"),
        "parents": {str(f.relative_to(root)): digest(f) for f in parents(root)},
        "settings": [list(key) for key in tasks()],
    }
    path = dest / "plan.json"
    if not path.exists():
        if dest.exists() and any(dest.iterdir()):
            raise ValueError("Use a new W1 location")
        write_json(path, expected, exclusive=True)
    if read_json(path) != expected:
        raise ValueError("W1 plan does not match the current inputs")
    return expected


def folder(dest, key):
    if key not in tasks():
        raise ValueError("Unregistered W1 trial")
    return dest / "-".join(map(str, key))


def check(dest, key):
    directory = folder(dest, key)
    proof = read_json(directory / "manifest.json")
    if (
        proof["plan"] != digest(dest / "plan.json")
        or proof["key"] != list(key)
        or set(proof["files"]) != OUTPUTS
    ):
        raise ValueError("Unexpected W1 trial inventory")
    verify_files(directory, proof["files"])
    return read_json(directory / "result.json")


def initialize(root, dest, key):
    rule, method, seed = key
    trial.seed_all(seed)
    base = parent(root, method, seed)
    config = read_json(HERE / "recipes/r39.json")
    arch, windows, fit = trial.materialize_config(config, method)
    plan = read_json(dest / "plan.json")
    spec = {
        "variant": "r39",
        "version": VERSION,
        "seed": seed,
        "arch": asdict(arch),
        "windows": asdict(windows),
        "fit": asdict(fit),
        "data": plan["data"],
        "rhythm_source": plan["rhythm"],
    }
    previous = read_json(base / "result.json")
    if (
        trial.compatible(read_json(base / "settings.json")["spec"]) != spec
        or digest(base / "best.pt") != previous["sha256"]
    ):
        raise ValueError("Incorrect parent checkpoint")
    model, inputs, cut = trial.load_model(base / "best.pt")
    bank = WindowBank(root, windows)
    if inputs != windows or model.cfg != arch or model.cfg.readout != 32:
        raise ValueError("Network or observation settings changed")
    np.testing.assert_array_equal(cut, previous["threshold"])
    np.testing.assert_array_equal(model.day_counts.numpy(), bank.day_counts)
    spec.update(
        variant="w1-" + rule, plan=digest(dest / "plan.json"), parent=previous["sha256"]
    )
    return model, bank, fit, spec, previous


def epoch_step(model, head, optimizer, bank, training, weights, fit, key, epoch):
    start = perf_counter()
    rule, _, seed = key
    model.train()
    rng = np.random.default_rng([seed, epoch + fit.epochs, 9917])
    positions = bank.positions("train")
    schedule = hashlib.sha256()
    steps = seen = count = coincidence = 0
    discordant = np.zeros(3, np.int64)
    values = np.zeros(6)
    for block in pairs.batches(positions, seed, epoch, fit.batch):
        codes = block.codes
        p, t = unpack(codes)
        a, b = block.left, block.shuffled
        coincidence += int(((p[a] == p[b]) & ((t[a] - t[b]) % pairs.WEEK == 0)).sum())
        x = torch_batch(bank.input(codes))
        length = recent_context(x, rng, fit.shorten_days)
        y = batch_targets(training, codes)
        y["future"], y["future_mask"] = bank.supervise(codes)
        masked = mask_current(x, fit.masking)
        truth = torch_batch(y)
        optimizer.zero_grad(set_to_none=True)
        taps = model.encode(x["x"], x["person"], x["phase"], x["signals"])
        output = model.heads(x, taps)
        base, pieces = losses(
            output,
            truth,
            weights,
            aux=fit.auxiliary,
            ssl=fit.ssl,
            reconstruction=masked,
        )
        extra, n = pairs.extra(rule, taps, head, truth["y"], weights, block)
        loss = base + pairs.STRENGTH * extra
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.parameters(), head], fit.clip, error_if_nonfinite=True
        )
        optimizer.step()
        values += np.r_[
            loss.detach().item(), pieces.numpy(), extra.detach().item()
        ] * len(codes)
        discordant += n.numpy()
        count += len(a)
        seen += len(codes)
        steps += 1
        # Also test identical sampling, retention of shorter histories, input
        # masks and the PyTorch RNG across the four treatments.
        for data in (
            codes,
            a,
            b,
            np.int64(length),
            masked[1].numpy(),
            torch.get_rng_state().numpy(),
        ):
            schedule.update(data.tobytes())
    if (steps, seen, count) != (791, 202464, 100800):
        raise ValueError("Mismatch in W1 training budget")
    return {
        "steps": steps,
        "hours": seen,
        "pairs": count,
        "coincidence": coincidence,
        "discordant": discordant.tolist(),
        "schedule": schedule.hexdigest(),
        "loss": (values / seen).tolist(),
        "train_s": perf_counter() - start,
    }


def train(root, dest, key):
    directory = folder(dest, key)
    model, bank, fit, spec, original = initialize(root, dest, key)
    settings = directory / "settings.json"
    if not settings.exists():
        write_json(
            settings,
            {"spec": spec, "environment": trial.environment(), "start": utc()},
            exclusive=True,
        )
    if read_json(settings)["spec"] != spec:
        raise ValueError("Different W1 recipe")
    training = targets(root, "train", bank.catalog)
    y = targets(root, "cal", bank.catalog)["y"]
    pos = training["y"].sum((0, 1))
    weights = torch.from_numpy(
        ((np.prod(training["y"].shape[:2]) - pos) / pos) ** fit.pos_power
    ).float()
    np.testing.assert_array_equal(weights.numpy(), original["pos_weight"])
    head = torch.nn.Parameter(torch.zeros(3, 32))
    opt = torch.optim.AdamW(
        [*model.parameters(), head], lr=LR, weight_decay=fit.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS, eta_min=0.13 * LR
    )
    logs, best = [], None
    path = directory / "resume.pt"
    if path.exists():
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["spec"] != spec:
            raise ValueError("Different W1 checkpoint")
        model.load_state_dict(record["weights"])
        head.detach().copy_(record["head"])
        opt.load_state_dict(record["optimizer"])
        scheduler.load_state_dict(record["schedule"])
        logs, best = record["logs"], record["best"]
        torch.set_rng_state(record["rng"])
        print(utc(), directory.name, "resume after", len(logs) - 1, flush=True)
    for epoch in range(len(logs), EPOCHS + 1):
        row = {"epoch": epoch, "lr": 0.0, "train_s": 0.0}
        if epoch:
            row["lr"] = opt.param_groups[0]["lr"]
            row.update(
                epoch_step(model, head, opt, bank, training, weights, fit, key, epoch)
            )
            scheduler.step()
        pred, row["cal_s"] = trial.predict(model, bank, "cal", scores_only=True)
        cut, value = choose_thresholds(y, pred["prob"])
        if not epoch:
            np.testing.assert_array_equal(cut, original["threshold"])
            np.testing.assert_allclose(
                value, original["cal"]["macro"], rtol=0, atol=1e-7
            )
        row.update(cut=cut.tolist(), calibration=value, at=utc())
        logs.append(row)
        if best is None or value > best["calibration"]:
            best = {
                **row,
                "weights": {k: v.clone() for k, v in model.state_dict().items()},
            }
        trial.save_pt(
            path,
            {
                "spec": spec,
                "weights": model.state_dict(),
                "head": head.detach(),
                "optimizer": opt.state_dict(),
                "schedule": scheduler.state_dict(),
                "logs": logs,
                "rng": torch.get_rng_state(),
                "best": best,
            },
        )
        write_json(directory / "epochs.json", logs)
        print(
            utc(),
            directory.name,
            epoch,
            f"cal={value:.5f}",
            round(row["train_s"], 2),
            flush=True,
        )
    write_json(directory / "epochs.json", logs)
    # The temporary auxiliary matrix never enters a deployable prediction.
    saved = directory / "best.pt"
    trial.save_pt(
        saved,
        {
            "format": trial.FORMAT,
            "spec": spec,
            "arch": spec["arch"],
            "windows": spec["windows"],
            "epoch": best["epoch"],
            "cut": best["cut"],
            "weights": best["weights"],
        },
    )
    predictor, _, cut = trial.load_model(saved)
    forecast, seconds = trial.predict(predictor, bank, "dev")
    trial.save_predictions(directory / "dev.npz", forecast)
    result = {
        **predictor.describe(bank.windows.steps),
        "rule": key[0],
        "method": key[1],
        "seed": key[2],
        "threshold": cut.tolist(),
        "sha256": digest(saved),
        "epoch": best["epoch"],
        "train_s": sum(r["train_s"] for r in logs),
        "calibration_s": sum(r["cal_s"] for r in logs),
        "infer_s": seconds,
        "dev": summarize(targets(root, "dev", bank.catalog), forecast, cut),
        "completed": utc(),
    }
    write_json(directory / "result.json", result)


def run(args):
    root, dest, key = args
    directory = folder(dest, key)
    directory.mkdir(exist_ok=True)
    with (directory / "lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not (directory / "manifest.json").exists():
            print(utc(), directory.name, "start", flush=True)
            train(root, dest, key)
            proof = {
                "plan": digest(dest / "plan.json"),
                "key": list(key),
                "files": {n: digest(directory / n) for n in OUTPUTS},
            }
            write_json(directory / "manifest.json", proof, exclusive=True)
        record = check(dest, key)
        print(utc(), directory.name, "complete", record["dev"]["macro"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.destination.resolve()
    os.umask(0o077)
    register(root, dest)
    items = [(root, dest, k) for k in tasks() if k[2] in args.seeds]
    if args.jobs == 1:
        for item in items:
            run(item)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, items))


if __name__ == "__main__":
    main()
