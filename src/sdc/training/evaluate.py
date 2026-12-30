"""The exam: a driver takes the same drives every time, on tracks it never trained on."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sdc.drivers.base import Agent
from sdc.simulator import rewards
from sdc.simulator.car import Car
from sdc.simulator.car_condition import Tuning
from sdc.simulator.env import BatchedEnv, End
from sdc.simulator.safety_brake import SafetySettings, guard
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track
from sdc.training.library import EvalRecorder

CRASHES = (End.CRASH, End.SPIN, End.STALL)  # the ends that count as a crash


@dataclass
class EvalResult:
    """Averages over all the drives."""

    laps: float  # the score
    crash_rate: float
    mean_return: float
    mean_speed: float  # m/s along the track
    # comfort: the mean g the passengers feel, and how much the controls move per second
    mean_g: float = 0.0
    jerk: float = 0.0
    # per metre driven: how much of it too close to a wall, and how much sliding
    wall: float = 0.0
    drift: float = 0.0

    def score(self, by: str) -> float:
        return self.mean_return if by == "return" else self.laps

    def as_row(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def evaluate(
    agent: Agent,
    car: Car,
    tracks: list[Track],
    settings: EnvSettings,
    cars: int,
    seed: int,
    stop: Callable[[], bool] = lambda: False,
    recorder: EvalRecorder | None = None,
    safety: SafetySettings | None = None,
    tuning: Tuning | None = None,
    watch: Callable[[BatchedEnv], None] = lambda env: None,
) -> EvalResult | None:
    """One drive per car on every track, same starts every time. None if `stop()` turned true
    before it finished. `watch` is shown the world after every step."""
    env = BatchedEnv(car, tracks[0], settings.replace(cars=cars), seed=seed)
    env.tune(tuning or Tuning())
    drives: list[tuple[float, ...]] = []  # one row per drive, in the order of EvalResult
    for k, track in enumerate(tracks):
        rows = drive_once(agent, env, track, seed + k, stop, recorder, safety, watch)
        if rows is None:
            return None
        drives += rows
    return EvalResult(*(float(np.mean(column)) for column in zip(*drives, strict=True)))


def drive_once(
    agent: Agent,
    env: BatchedEnv,
    track: Track,
    seed: int,
    stop: Callable[[], bool],
    recorder: EvalRecorder | None,
    safety: SafetySettings | None,
    watch: Callable[[BatchedEnv], None] = lambda env: None,
) -> list[tuple[float, ...]] | None:
    """Every car drives `track` until its drive ends."""
    obs = env.reset(seed=seed, track=track)
    forget = getattr(agent, "forget", None)  # a driver with a memory starts with an empty one
    if forget is not None:
        forget()
    if recorder is not None:
        recorder.start(track)
    total, terms = np.zeros(env.n), np.zeros((env.n, len(rewards.TERMS)))
    laps, ends = np.zeros(env.n), [""] * env.n
    finished = np.zeros(env.n, dtype=bool)
    rows: list[tuple[float, ...]] = []
    while not finished.all():
        if stop():
            return None
        controls = agent.to_controls(agent.choose_action(obs, env.context, deterministic=True))
        if safety is not None:
            controls = guard(env, controls, safety)[0]
        if recorder is not None:
            recorder.record(env, controls, ~finished)
        out = env.step(controls)
        watch(env)
        if forget is not None:
            forget(out.terminated | out.truncated)
        total += np.where(finished, 0, out.reward)
        terms += np.where(finished[:, None], 0, out.terms)
        done = (out.terminated | out.truncated) & ~finished
        for i in np.flatnonzero(done):
            metres, seconds = out.episode_progress[i], out.episode_steps[i] * env.agent_dt
            laps[i], ends[i] = metres / track.length, End(int(out.end[i])).name.lower()
            crashed = out.end[i] in CRASHES
            rows.append(
                (
                    laps[i],
                    crashed,
                    total[i],
                    metres / seconds,
                    terms[i, rewards.G_FORCE] / seconds,
                    terms[i, rewards.JERK] / seconds,
                    terms[i, rewards.WALL] / max(metres, 1.0),
                    terms[i, rewards.DRIFT] / max(metres, 1.0),
                )
            )
        finished |= done
        obs = out.obs
    if recorder is not None:
        recorder.finish(list(laps), ends)
    return rows
