"""N1 command dispatch. The final branch has an independent guard inside the generator."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("prefix", "audit", "prepare", "fit", "seal"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "prefix":
        data.build(root, args.encoder, args.jobs)
    elif args.action == "audit":
        data.verify(root)
        data.verify_schedules(root, False)
    else:
        from . import study

        if args.action == "prepare":
            study.prepare_once(root)
        elif args.action == "fit":
            study.fit(root, args.shard, args.shards)
        else:
            study.seal(root)


if __name__ == "__main__":
    main()
