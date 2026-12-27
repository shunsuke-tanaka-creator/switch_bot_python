"""One reproducible neural fit. Development only. Final-year scoring lives elsewhere."""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .common import HERE, VERSION, digest, read_json, source_digest, utc, write_json
from .metrics import choose_thresholds, rows_to_fields, summarize
from .network import (
    NEURAL,
    Architecture,
    MultiRate,
    decisions,
    losses,
    mask_current,
    torch_batch,
)
from .objectives import batches
from .prepare import features_dir
from .temporal_fit import change_weight, recent_context
from .windows import WindowBank, Windows, batch_targets, path_targets, targets

TRAINER_FILES = (
    "network.py",
    "windows.py",
    "metrics.py",
    "trial.py",
    "rhythm.py",
    "temporal_fit.py",
    "temporal_readout.py",
    "daily_update.py",
    "objectives.py",
    "reference.py",
    "transitions.py",
)
FORMAT = "anormal-research-checkpoint-1"


@dataclass(frozen=True)
class Fit:
    epochs: int = 12
    batch: int = 256
    lr: float = 0.002
    weight_decay: float = 0.003
    auxiliary: float = 0.16
    ssl: float = 0.025
    masking: float = 0.2
    focal: float = 0.0
    keep_short_bce: bool = False
    pos_power: float = 0.55
    clip: float = 1.0
    edge_strength: float = 0.0
    shorten_days: float = 0.0
    person_batches: bool = False
    soft_f1: float = 0.0
    average_from: int = 0

    def __post_init__(self):
        if self.keep_short_bce and self.focal <= 0:
            raise ValueError("To vary focal loss by horizon set a positive exponent")
        if (
            not isinstance(self.average_from, int)
            or self.average_from < 0
            or self.average_from > self.epochs
        ):
            raise ValueError("Parameter averaging must start within the training run")
        if not np.isfinite(self.soft_f1) or self.soft_f1 < 0 or (self.soft_f1 and not self.person_batches):
            raise ValueError("Per-person F1 needs homogeneous batches and a nonnegative weight")
        if (
            not np.isfinite(self.edge_strength)
            or self.edge_strength < 0
            or not 0 <= self.shorten_days <= 1
        ):
            raise ValueError("Invalid temporal intervention")


def environment():
    def git(args):
        return subprocess.run(
            ["git", "-C", str(HERE), *args], text=True, capture_output=True
        ).stdout.strip()

    return dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        versions={k: metadata.version(k) for k in ("torch", "numpy", "scipy", "scikit-learn")},
        commit=git(["rev-parse", "HEAD"]),
        dirty=bool(git(["status", "--porcelain"])),
        threads=torch.get_num_threads(),
        host_cpu=platform.machine(),
    )


def seed_all(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_pt(path, state):
    path = Path(path)
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    os.replace(temp, path)


def save_predictions(path, predictions):
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **predictions)
    os.replace(temp, path)


def load_model(file):
    state = torch.load(file, weights_only=True, map_location="cpu")
    if state["format"] != FORMAT:
        raise ValueError("Not an offline 1101 checkpoint")
    model = MultiRate(Architecture(**state["arch"]), state["weights"]["day_counts"])
    model.load_state_dict(state["weights"], strict=True)
    return model.eval(), Windows(**state["windows"]), np.array(state["cut"], dtype=np.float32)


@torch.inference_mode()
def predict(net, bank, part, batch_size=512, *, scores_only=False, embeddings=False, codes=None):
    positions = bank.positions(part) if codes is None else np.asarray(codes).reshape(-1)
    rows = defaultdict(list)
    net.eval()
    start = perf_counter()
    for i in range(0, positions.size, batch_size):
        codes = positions.ravel()[i : i + batch_size]
        obs = torch_batch(bank.input(codes))
        output = net(obs)
        rows["prob"].append(torch.sigmoid(output["logits"]).numpy())
        if not scores_only:
            ids, confidence, margin = decisions(output["similarity"])
            rows["ids"].append(ids.numpy().astype(np.int16))
            rows["confidence"].append(confidence.numpy())
            rows["margin"].append(margin.numpy())
            rows["ema"].append(output["ema"].numpy())
        if embeddings:
            rows["place"].append(output["place"].numpy())
            rows["behavior"].append(output["behavior"].numpy())
            rows["representation"].append(output["representation"].numpy())
    results = rows_to_fields(rows, positions.shape)
    return results, perf_counter() - start


def train_epoch(net, optimizer, training, obs, weights, fit, seed, epoch):
    begin = perf_counter()
    net.train()
    positions = obs.positions("train")
    shorten_rng = np.random.default_rng([seed, epoch, 9917]) if fit.shorten_days else None
    totals = np.zeros(5)
    for codes in batches(positions, fit.batch, seed, epoch, fit.person_batches):
        batch = torch_batch(obs.input(codes))
        if fit.shorten_days:
            recent_context(batch, shorten_rng, fit.shorten_days)
        data = batch_targets(training, codes)
        path_loss = net.cfg.path_loss if net.cfg.omit != 2 else 0.0
        if path_loss:
            data.update(path_targets(training, codes, obs, batch["x"][2].shape[1]))
        masked = None
        if fit.ssl:
            data["future"], data["future_mask"] = obs.supervise(codes)
            masked = mask_current(batch, fit.masking)
        optimizer.zero_grad(set_to_none=True)
        comparison = net(batch)
        cost, pieces = losses(
            comparison,
            torch_batch(data),
            weights,
            focal=fit.focal,
            keep_short_bce=fit.keep_short_bce,
            soft_f1=fit.soft_f1,
            path_loss=path_loss,
            aux=fit.auxiliary,
            ssl=fit.ssl,
            reconstruction=masked,
        )
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), fit.clip, error_if_nonfinite=True)
        optimizer.step()
        totals += np.r_[float(cost.detach()), pieces.numpy()] * len(codes)
    return (totals / positions.size).tolist(), perf_counter() - begin


def experiment_folder(root, variant, method, seed):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", variant):
        raise ValueError("Use a unique trial name")
    return Path(root) / "runs" / variant / method / f"s{int(seed)}"


def materialize_config(config, method):
    params = {k: dict(config.get(k, {})) for k in ("arch", "windows", "fit")}
    for k, args in config.get("methods", {}).get(method, {}).items():
        params[k].update(args)
    windows = Windows(**params["windows"])
    architecture = Architecture(method=method, rhythm=windows.rhythm, **params["arch"])
    if architecture.bridge == "latest" and windows.fixed_day:
        raise ValueError("Only pass fine summaries when the coarse endpoints coincide")
    if architecture.trajectory != "last" and windows.annual:
        raise ValueError("Day-state comparisons require equally spaced days")
    if architecture.path_loss and windows.phase_enabled:
        raise ValueError("Use only the phase encoded in each historical observation")
    return architecture, windows, Fit(**params["fit"])


def compatible(spec):
    """Expand newly introduced default options when reusing a completed earlier fit.

    Incomplete trials also check source hashes before continuing training.
    """
    out = dict(spec)
    for k, kind in (("windows", Windows), ("arch", Architecture), ("fit", Fit)):
        if k in out:
            out[k] = asdict(kind(**out[k]))
    return out


def bind_signals(root, spec, windows):
    if windows.rhythm:
        from .rhythm import build

        spec["rhythm_source"] = digest(build(root) / "manifest.json")


def run(root, config, method, seed):
    root = Path(root)
    variant = config["name"]
    dest = experiment_folder(root, variant, method, seed)
    dest.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (dest / "lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if method == "weekday":
            from .weekday import run_weekday

            return run_weekday(root, config, dest)
        return run_neural(root, config, method, seed, dest)


def run_neural(root, config, method, seed, dest):
    seed_all(seed)
    arch, windows, fit = materialize_config(config, method)
    manifest = digest(features_dir(root) / "manifest.json")
    identity = dict(
        arch=asdict(arch),
        windows=asdict(windows),
        fit=asdict(fit),
        seed=int(seed),
        data=manifest,
        variant=config["name"],
        version=VERSION,
    )
    bind_signals(root, identity, windows)
    settings = dest / "settings.json"
    result = dest / "result.json"
    best = dest / "best.pt"
    resume = dest / "resume.pt"
    if settings.exists():
        old = read_json(settings)
        if compatible(old["spec"]) != identity:
            raise RuntimeError("Trial collision. Choose a new name")
        if result.exists():
            saved = read_json(result)
            if digest(best) != saved["sha256"]:
                raise RuntimeError("Checkpoint checksum mismatch")
            return saved
        if old["code"] != source_digest(TRAINER_FILES):
            raise ValueError("Restore the original trainer before resuming")
    else:
        write_json(
            settings,
            dict(spec=identity, environment=environment(), code=source_digest(TRAINER_FILES), start=utc()),
            exclusive=True,
        )
    obs = WindowBank(root, windows)
    train = targets(root, "train", obs.catalog)
    if fit.edge_strength:
        train["edge"] = change_weight(train["y"], fit.edge_strength)
    cal = targets(root, "cal", obs.catalog)
    n = train["y"].sum(axis=(0, 1))
    weights = torch.from_numpy(((np.prod(train["y"].shape[:2]) - n) / n) ** fit.pos_power).float()
    net = MultiRate(arch, obs.day_counts)
    optimizer = torch.optim.AdamW(net.parameters(), lr=fit.lr, weight_decay=fit.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=fit.epochs, eta_min=fit.lr * 0.13
    )
    # Average epoch-end snapshots. Optimize only the original weights. At each
    # epoch evaluate exactly ONE model, preserving the calibration budget.
    averaged = torch.optim.swa_utils.AveragedModel(net) if fit.average_from else None
    logs = []
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        net.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["rng"])
        logs = saved["logs"]
        if averaged is not None:
            averaged.load_state_dict(saved["averaged"])
    for epoch in range(len(logs) + 1, fit.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss, seconds = train_epoch(net, optimizer, train, obs, weights, fit, seed, epoch)
        schedule.step()
        candidate = net
        if averaged is not None and epoch >= fit.average_from:
            averaged.update_parameters(net)
            candidate = averaged.module
        predictions, cal_time = predict(candidate, obs, "cal", scores_only=True)
        cut, score = choose_thresholds(cal["y"], predictions["prob"])
        record = dict(
            epoch=epoch,
            at=utc(),
            train_s=seconds,
            cal_s=cal_time,
            lr=lr,
            loss=loss,
            threshold=cut.tolist(),
            calibration=score,
            average_count=int(averaged.n_averaged) if averaged is not None else 0,
        )
        improved = not logs or score > max(r["calibration"] for r in logs)
        logs.append(record)
        if improved:
            save_pt(
                best,
                dict(
                    format=FORMAT,
                    weights=candidate.state_dict(),
                    arch=asdict(arch),
                    windows=asdict(windows),
                    cut=cut.tolist(),
                    epoch=epoch,
                    spec=identity,
                    catalog=obs.catalog,
                ),
            )
        save_pt(
            resume,
            dict(
                weights=net.state_dict(),
                optimizer=optimizer.state_dict(),
                averaged=averaged.state_dict() if averaged is not None else None,
                schedule=schedule.state_dict(),
                rng=torch.get_rng_state(),
                logs=logs,
            ),
        )
        write_json(dest / "epochs.json", logs)
        print(config["name"], method, seed, epoch, f"cal={score:.5f} train={seconds:.1f}s", flush=True)
    net, _, cut = load_model(best)
    calibration, cal_seconds = predict(net, obs, "cal")
    dev, dev_seconds = predict(net, obs, "dev")
    dev_truth = targets(root, "dev", obs.catalog)
    save_predictions(dest / "dev.npz", dev)
    save_predictions(dest / "cal.npz", calibration)
    optimal = max(logs, key=lambda r: r["calibration"])
    info = dict(
        **net.describe(windows.steps),
        variant=config["name"],
        seed=seed,
        method=method,
        epoch=optimal["epoch"],
        threshold=cut.tolist(),
        pos_weight=weights.tolist(),
        train_s=sum(row["train_s"] for row in logs),
        calibration_s=cal_seconds + sum(row["cal_s"] for row in logs),
        infer_s=dev_seconds,
        sha256=digest(best),
        completed=utc(),
        cal=summarize(cal, calibration, cut),
        dev=summarize(dev_truth, dev, cut),
    )
    if abs(info["cal"]["macro"] - optimal["calibration"]) > 1.0e-7:
        raise ArithmeticError("Reloaded score differs from selected epoch")
    write_json(result, info, exclusive=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("method", choices=(*NEURAL, "weekday"))
    parser.add_argument("seed", type=int)
    opts = parser.parse_args()
    result = run(opts.root, read_json(opts.config), opts.method, opts.seed)
    print("dev", result["dev"]["macro"])


if __name__ == "__main__":
    main()
