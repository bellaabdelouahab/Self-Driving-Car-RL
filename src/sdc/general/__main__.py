"""The same learner with the same settings on every task: `python -m sdc.general --out x.jsonl`.

Adds one line of JSON per run: the task, the kind of memory, the seed, and every test."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import jax

from sdc.general import tasks
from sdc.general.learner import Learner, LearnerSettings

COPIES = 1024
EXAM_COPIES = 256
STEPS = {"Pendulum": 4_000_000, "BlindPendulum": 4_000_000, "Drone": 8_000_000}
CAR_STEPS = 20_000_000
KINDS = {"now": {}, "looks": {"looks": 4}, "memory": {"memory": 256}}


def cars(
    path: str, seed: int, copies: int = COPIES, roads: int | None = None, told: bool = False
) -> tuple[tasks.Task, tasks.Task]:
    """The car with the settings in the file at `path`, and an exam on roads it hasn't seen."""
    from sdc.gpu.env import GpuEnv
    from sdc.simulator.car import Car
    from sdc.simulator.random_tracks import TrackPool
    from sdc.training.settings import TrainSettings

    s = TrainSettings.load(Path(path))
    car = Car.builtin(s.car)
    practice = TrackPool(roads or s.train_tracks, seed=seed, settings=s.tracks).tracks
    new = TrackPool(32, seed=50_000, settings=s.tracks).tracks
    return (
        tasks.Cars(GpuEnv(car, practice, s.env, copies), told),
        tasks.Cars(GpuEnv(car, new, s.env, EXAM_COPIES), told),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tasks", nargs="+", default=list(STEPS), help="names, or car settings files")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, help="of practice, instead of the task's own")
    p.add_argument("--copies", type=int, default=COPIES, help="that practise at once")
    p.add_argument("--roads", type=int, help="the car practises on, instead of the file's")
    p.add_argument("--told", action="store_true", help="the car senses its grip and faults")
    p.add_argument("--change", type=json.loads, default={}, help="learner settings, as JSON")
    p.add_argument("--tests", type=int, default=10)
    p.add_argument("--save", type=Path, help="a folder for the trained players")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for seed in args.seeds:
        for name in args.tasks:
            exam: tasks.Task | None = None
            task: tasks.Task
            if name in STEPS:
                task, steps = getattr(tasks, name)(args.copies), STEPS[name]
            else:
                (task, exam), steps = (
                    cars(name, seed, args.copies, args.roads, args.told),
                    CAR_STEPS,
                )
            for kind in args.kinds:
                began = time.time()
                learner = Learner(
                    task,
                    LearnerSettings().replace(**{**KINDS[kind], **args.change}),
                    exam,
                    args.steps or steps,
                )
                tests = learner.run(args.steps or steps, seed, args.tests)
                row = {"task": Path(name).stem, "kind": kind, "seed": seed, "tests": tests}
                row |= {"change": args.change, "copies": args.copies, "roads": args.roads}
                row["told"] = args.told
                with open(args.out, "a") as f:
                    f.write(json.dumps({**row, "seconds": round(time.time() - began)}) + "\n")
                print(json.dumps({**row, "tests": tests[-1]}), flush=True)
                if args.save:
                    told = "_told" if args.told else ""
                    learner.save(args.save / f"{Path(name).stem}_{kind}{told}_{seed}.npz")
                # the next run needs the room this one took on the GPU
                del learner
                gc.collect()
                jax.clear_caches()  # type: ignore[no-untyped-call]


if __name__ == "__main__":
    main()
