"""Explicit N1 phases. Nothing here updates an online model, service or participant."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import PLAN, data

ACTIONS = (
    "prefix",
    "audit",
    "prepare",
    "fit",
    "seal",
    "dev",
    "select",
    "final",
    "audit-final",
    "forecast",
    "tables",
    "verify",
    "replay",
    "keyboard",
    "exercise",
    "publish",
)


def dispatch(args):
    root = args.root.resolve()
    action = args.action
    if action == "prefix":
        return data.build(root, args.encoder, args.jobs)
    if action in ("audit", "audit-final"):
        final = action == "audit-final"
        data.verify(root, final=final)
        return data.verify_schedules(root, final)
    if action in ("prepare", "fit", "seal"):
        from . import study

        if action == "prepare":
            return study.prepare_once(root)
        if action == "fit":
            return study.fit(root, args.shard, args.shards)
        return study.seal(root)
    if action == "dev":
        from . import development

        return development.evaluate(root, args.jobs)
    if action in ("select", "final"):
        from . import selection

        if action == "select":
            return selection.close(root)
        return selection.final_data(root, args.encoder, args.jobs)
    if action in ("forecast", "replay"):
        from . import forecast

        if action == "forecast":
            return forecast.run(root, args.jobs)
        return forecast.replay(root, args.jobs)
    if action in ("tables", "verify"):
        from . import forecast, results

        if action == "tables":
            return results.score(root)
        forecast.proof(root)
        print("Verified", results.proof(root), flush=True)
        return None
    if action in ("keyboard", "exercise"):
        from . import feedback

        if action == "exercise":
            return feedback.exercise(root)
        seed = args.seed
        if seed is None:
            seed = 0 if args.method == "weekday" else PLAN["seeds"][0]
        return feedback.interactive(root, args.method, seed, args.person, args.axis)
    if action == "publish":
        from . import bundles

        if args.output is None:
            raise ValueError("Specify the separate --output directory")
        return bundles.publish(root, args.output.resolve())
    raise ValueError("Unsupported study phase")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    p.add_argument("--output", type=Path)
    p.add_argument("--method", choices=PLAN["methods"], default="independent")
    p.add_argument("--seed", type=int, choices=(0, *PLAN["seeds"]))
    p.add_argument(
        "--person", choices=PLAN["participants"], default=PLAN["participants"][0]
    )
    p.add_argument(
        "--axis", choices=("current", "daily", "place", "task"), default="place"
    )
    dispatch(p.parse_args())


if __name__ == "__main__":
    main()
