"""Make a car driver of the general learner into a run folder the app can open:
`python -m sdc.general.export player.npz experiments/any_track.json folder`."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from sdc.drivers.load import load_player
from sdc.drivers.memory import memory_path
from sdc.drivers.sac import SAC
from sdc.general.__main__ import cars
from sdc.general.learner import Learner, LearnerSettings
from sdc.gpu.sac import keras_weights
from sdc.simulator.car import Car
from sdc.simulator.env import BatchedEnv
from sdc.simulator.random_tracks import TrackPool
from sdc.training.evaluate import evaluate
from sdc.training.library import EvalRecorder
from sdc.training.run_folder import add_row
from sdc.training.settings import TrainSettings


def export(player: Path, settings: Path, folder: Path, size: int) -> None:
    """`size` is that of the memory and the network, as it was trained."""
    s = TrainSettings.load(settings)
    s = s.replace(sac=s.sac.replace(hidden=(size, size)))
    task, _ = cars(str(settings), 0, 8, 1)
    learner = Learner(task, LearnerSettings(memory=size, hidden=(size, size)))
    learner.load(player)
    c = learner.carry
    folder.mkdir(parents=True, exist_ok=True)
    s.save(folder / "settings.json")

    small = s.sac.replace(batch_size=1, replay_size=1)
    actor = SAC(learner.inputs + size, 0, small)
    actor.actor.set_weights(keras_weights(c["average"]))
    best = folder / "best.keras"
    actor.save_policy(best)
    memory: dict[str, Any] = {k: np.asarray(c["lstm"][k], np.float16) for k in ("wx", "wh", "b")}
    mean, var, _ = map(np.asarray, c["seen"])
    np.savez_compressed(memory_path(best), mean=mean, spread=np.sqrt(var + 1e-6), **memory)

    # its exam, for the app to show
    car, tracks = Car.builtin(s.car), TrackPool(4, seed=10_000, settings=s.tracks).tracks
    env = BatchedEnv(car, tracks[0], s.env)
    agent = load_player(best, env.obs_size, env.context_size, s.sac)
    recorder = EvalRecorder()
    result = evaluate(agent, car, tracks, s.exam_env, 4, s.seed, recorder=recorder)
    assert result is not None  # nothing stops it
    recorder.save(folder / "episodes" / f"{s.transitions}.npz")
    add_row(folder / "eval.csv", {"transitions": s.transitions, **result.as_row()})
    print(result.as_row())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("player", type=Path)
    p.add_argument("settings", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--size", type=int, default=512)
    args = p.parse_args()
    export(args.player, args.settings, args.folder, args.size)
