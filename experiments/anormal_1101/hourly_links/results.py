"""Score all T1 conditions and separate changing the input length from adding links."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import release, uncertainty
from ..common import CLOCK, HERE, digest, load_npz, read_json, write_json
from ..native.results import audit, scoring_episodes
from ..network import MODES
from ..prepare import features_dir
from ..quality import dump_csv
from ..windows import targets
from . import study
from .model import RULES

SETTINGS = ("base", *RULES)
PAIRS = (
    ("aligned", "extended"),
    ("extended", "recent"),
    ("recent", "base"),
    ("aligned", "recent"),
)


def locate(root, dest, key):
    rule, method, seed = key
    if rule == "base" or (method == "weekday" and rule == "recent"):
        folder = study.parent(root, method, seed)
        record = read_json(folder / "result.json")
        weight = "statistics.npz" if method == "weekday" else "best.pt"
        if record["sha256"] != digest(folder / weight):
            raise ValueError("Incompatible parent")
        return folder, record
    t = study.WEEKDAY if method == "weekday" else key
    folder = study.path(dest, t)
    rec = study.check(dest, t)
    if method != "weekday":
        original = read_json(study.parent(root, method, seed) / "result.json")
        logs = read_json(folder / "epochs.json")
        best = max(logs, key=lambda x: x["calibration"])
        if (
            rec["parameters"] != original["parameters"]
            or rec["sha256"] != digest(folder / "selected.pt")
            or (rec["rule"], rec["method"], rec["seed"]) != key
            or [r["epoch"] for r in logs] != list(range(study.EPOCHS + 1))
            or best["epoch"] != rec["epoch"]
            or best["cut"] != rec["threshold"]
        ):
            raise ValueError("Different training protocol or checkpoint")
    elif rec["sha256"] != digest(folder / "statistics.npz"):
        raise ValueError("Different expanded statistical model")
    return folder, rec


def effects(blocks):
    """Rows are paired across the input, connection and method dimensions."""

    def summarize_diff(name, contrast, values, draws):
        # The first is [seed, horizon], the second is [replicate, horizon].
        for i, label in enumerate((*CLOCK, "macro")):
            v, d = [x[:, i] if label != "macro" else x.mean(1) for x in (values, draws)]
            yield {
                "setting": name,
                "scope": label,
                "contrast": contrast,
                "estimate": float(v.mean()),
                "seeds": 1 if contrast == "weekday" else len(v),
                "seed_sd": None if contrast == "weekday" else float(v.std(ddof=1)),
                **uncertainty.percentile(d),
            }

    est, boot = {}, {}
    for rule in SETTINGS:
        x = blocks[rule]
        yield from ({"setting": rule, **r} for r in uncertainty.comparisons(x))
        est[rule] = uncertainty.f1_values(x.sum(3)).mean(2)
        boot[rule] = np.moveaxis(uncertainty.bootstrap(x)[1], 1, 0)
    for high, low in PAIRS:
        name = f"{high}-{low}"
        delta = est[high] - est[low]
        resamples = boot[high] - boot[low]
        for i, method in enumerate(MODES):
            yield from summarize_diff(name, method, delta[i], resamples[i])
        if high == "aligned" and low == "extended":
            i, j = MODES.index("independent"), MODES.index("shared")
            yield from summarize_diff(
                name,
                "independent-shared",
                delta[i] - delta[j],
                resamples[i] - resamples[j],
            )


def build(root, dest):
    study.register(root, dest)
    truth = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))
    events, underway = scoring_episodes(root)
    rows, totals = [], {}
    for rule in SETTINGS:
        for m in MODES:
            for seed in (0,) if m == "weekday" else study.SEEDS:
                key = (rule, m, seed)
                folder, result = locate(root, dest, key)
                fields = load_npz(folder / "dev.npz")
                metrics, series = audit(
                    truth, result, fields, result["threshold"], result["dev"], events
                )
                totals[key] = series
                reference = (
                    ("base" if rule in ("base", "recent") else "extended")
                    if m == "weekday"
                    else rule
                )
                rows.append(
                    {
                        "setting": rule,
                        "method": m,
                        "seed": seed,
                        "source_setting": reference,
                        "encoder_mac": result.get("encoder_mac"),
                        **metrics,
                    }
                )
    blocks = {
        rule: np.stack(
            [
                np.stack(
                    [totals[rule, m, 0 if m == "weekday" else s] for s in study.SEEDS]
                )
                for m in MODES
            ]
        )
        for rule in SETTINGS
    }
    pairs = list(effects(blocks))
    directory = dest / "tables"
    dump_csv(directory / "seeds.csv", rows)
    dump_csv(directory / "intervals.csv", pairs)
    center = [
        row
        for row in pairs
        if row["setting"] == "aligned-extended"
        and row["contrast"] in ("independent", "independent-shared")
        and row["scope"] == "macro"
    ]
    checks = {
        "changes": center,
        "protocol": digest(dest / "plan.json"),
        "hours": int(np.prod(truth["y"].shape[:2])),
        "underway": underway,
        "intervals": len(pairs),
        "rows": len(rows),
        "distinct_fits": len(
            {(r["source_setting"], r["method"], r["seed"]) for r in rows}
        ),
        "files": {f: digest(directory / f) for f in ("seeds.csv", "intervals.csv")},
    }
    saved = directory / "checks.json"
    if saved.exists() and read_json(saved) != checks:
        raise ArithmeticError("Result tables differ from the previous replay")
    write_json(saved, checks)
    return checks


def bundle(root, dest, path):
    files = [dest / "plan.json"]
    for k in study.tasks():
        folder = study.path(dest, k)
        study.check(dest, k)
        manifest = folder / "manifest.json"
        files.append(manifest)
        files.extend(folder / name for name in read_json(manifest)["files"])
    files.extend(
        dest / "tables" / n for n in ("checks.json", "seeds.csv", "intervals.csv")
    )
    members = {
        "T1.md": HERE / "hourly_links/README.md",
        "PLAN.md": HERE / "hourly_links/PLAN.md",
    }
    release.attach(members, root, study.parent_files(root), "prefix")
    release.attach(members, dest, files, "t1")
    release.write_zip(path, members)
    return {"archive": path.name, "files": len(members), "sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if not (dest / "plan.json").is_file():
        raise ValueError("Use a complete T1 output directory")
    print(build(root, dest), flush=True)
    if args.zip:
        print(bundle(root, dest, args.zip))


if __name__ == "__main__":
    main()
