"""Equal-budget, all-seed training on the three predeclared input distributions."""

from __future__ import annotations

from .. import sweep, trial
from ..common import (
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..network import MODES
from ..prepare import features_dir
from ..rhythm import directory
from . import PLAN, views


def tasks():
    if PLAN["methods"] != list(MODES):
        raise ValueError("Missing method")
    return list(sweep.grid([sweep.recipe_file(PLAN["recipe"])], MODES, PLAN["seeds"]))


def job_path(root, arm, task):
    return trial.experiment_folder(views.base_dir(root, arm), *task[1:])


def name(task):
    return f"{task[2]}-s{task[3]}"


def code():
    return source_digest(
        (
            "cadence/training.py",
            "sweep.py",
            "weekday.py",
            "recipes/r39.json",
            *trial.TRAINER_FILES,
        )
    )


def check_job(root, arm, task):
    recipe, variant, method, seed = task
    folder = job_path(root, arm, task)
    statistical = method == "weekday"
    file = "statistics.npz" if statistical else "best.pt"
    settings = read_json(folder / "settings.json")
    spec = settings["spec"]
    result = read_json(folder / "result.json")
    arch, windows, fit = trial.materialize_config(read_json(recipe), method)
    base = views.directory(root, arm)
    files = read_json(base / "manifest.json")["files"]
    if (
        spec["version"] != VERSION
        or (spec["variant"], spec["seed"]) != (variant, seed)
        or (result["variant"], result["method"], result["seed"])
        != (variant, method, seed)
        or settings["code"] != source_digest(settings["code"])
        or settings["environment"]["threads"] != 1
        or spec["data"] != files[str(features_dir(".") / "manifest.json")]
        or spec["rhythm_source"] != files[str(directory(".") / "manifest.json")]
        or spec["windows"] != vars(windows)
        or digest(folder / file) != result["sha256"]
    ):
        raise ValueError(f"Wrong data, training recipe or saved model for {name(task)}")
    if statistical:
        from ..weekday import options

        if (
            spec["settings"] != options(read_json(recipe))
            or spec["pos_power"] != fit.pos_power
        ):
            raise ValueError("Different weekday settings")
    elif spec["arch"] != vars(arch) or spec["fit"] != vars(fit):
        raise ValueError("Different neural settings")
    members = ["settings.json", "result.json", "cal.npz", "dev.npz", file]
    if not statistical:
        members.append("epochs.json")
    return {str((folder / m).relative_to(root)): digest(folder / m) for m in members}


def verify(root, arm):
    base = views.base_dir(root, arm)
    record = read_json(base / "complete.json")
    if (
        record["inputs"] != views.inputs(root, arm)
        or record["code"] != code()
        or record["tasks"] != [name(t) for t in tasks()]
    ):
        raise ValueError("Input, schedule or training code changed")
    verify_files(root, record["files"])
    return record


def fit(root, arm, jobs):
    if (root / "selection.json").exists() or (
        root / "corpus" / VERSION / "final.json"
    ).exists():
        raise ValueError("Do not refit after the follow-up has been sealed")
    base = views.base_dir(root, arm)
    done = base / "complete.json"
    if done.exists():
        return verify(root, arm)
    planned = tasks()
    with views.prefix(root, arm, fitting=True) as work:
        todo = []
        for task in planned:
            if not (job_path(root, arm, task) / "result.json").exists():
                todo.append(task)
            else:
                check_job(root, arm, task)
        print(utc(), arm, "scheduled", len(planned), "remaining", len(todo), flush=True)
        sweep.launch_jobs(work, todo, jobs)
        table = sweep.index(base)
        if len(table) != len(planned) or any(r["status"] != "done" for r in table):
            raise ValueError("Incomplete or unexpected training roster")
        files = {
            str(p.relative_to(root)): digest(p)
            for p in (
                base / "development.csv",
                views.directory(root, arm) / "manifest.json",
            )
        }
        for task in planned:
            files.update(check_job(root, arm, task))
        record = dict(
            code=code(),
            inputs=views.inputs(root, arm),
            files=files,
            tasks=[name(t) for t in planned],
        )
        write_json(done, record, exclusive=True)
    print(utc(), arm, "complete", digest(done), flush=True)
    return record
