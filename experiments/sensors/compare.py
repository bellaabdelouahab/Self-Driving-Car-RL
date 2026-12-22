"""Score trained runs on tracks none of them was trained or picked on:
`python experiments/sensors/compare.py RUN_FOLDER... [--tracks 12] [--cars 8]`.

Every run drives the same tracks from the same starts for 120 s, with its own sensors.
"""

import argparse
from pathlib import Path

import numpy as np

from sdc.agents.policy import load_player
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv
from sdc.sim.track_gen import TrackPool
from sdc.training.trainer import TrainSettings, evaluate

SEED = 777_000  # far from the training (seed) and evaluation (seed + 10,000) tracks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--tracks", type=int, default=12)
    p.add_argument("--cars", type=int, default=8)
    args = p.parse_args()
    for folder in args.runs:
        s = TrainSettings.load(folder / "settings.json")
        car = Car.builtin(s.car)
        tracks = TrackPool(args.tracks, seed=SEED, settings=s.tracks).tracks
        env = BatchedEnv(car, tracks[0], s.env)
        agent = load_player(folder / "best.keras", env.obs_size, env.context_size, s.sac)
        settings = s.env.replace(episode_seconds=120.0)
        found = [
            evaluate(agent, car, [t], settings, args.cars, SEED + k) for k, t in enumerate(tracks)
        ]
        rows = np.array(
            [[r.laps, r.crash_rate, r.mean_speed, r.mean_g, r.jerk] for r in found if r is not None]
        )
        laps, crashed, speed, g, jerk = rows.mean(axis=0)
        print(f"{folder.name:16s} laps {laps:.2f}  crashed {crashed:.1%}  {speed:.2f} m/s  "
              f"{g:.2f} g  jerk {jerk:.2f}  by track {np.round(rows[:, 0], 2).tolist()}",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
