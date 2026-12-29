"""Training on a GPU, thousands of cars at once. The run folder it leaves is like any other.

The driving and learning happen in one compiled call (loop.py), repeated here until the run is
done. In between, this logs how it goes and saves. The driver takes its exams on the ordinary
simulator, on the CPU, while the GPU goes on training. It trains SAC, with or without a memory.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sdc.drivers import sac as keras_sac
from sdc.drivers.memory import Remembering, memory_path
from sdc.gpu import goals
from sdc.gpu.env import GpuEnv
from sdc.gpu.loop import Loop
from sdc.gpu.sac import keras_weights
from sdc.gpu.saving import networks_of, read_state, write_state
from sdc.settings import SettingsError
from sdc.simulator.car import Car
from sdc.training.evaluate import EvalResult, evaluate
from sdc.training.goals import Curriculum
from sdc.training.library import EvalRecorder
from sdc.training.run_folder import (
    add_row,
    exam_tracks,
    last_checkpoint,
    new_checkpoint,
    open_run,
    training_tracks,
)
from sdc.training.settings import TrainSettings

log = logging.getLogger(__name__)


def next_after(now: int, planned: int, every: int) -> int:
    """The next time something is due; one call can pass several."""
    while planned <= now:
        planned += every
    return planned


class GpuTrainer:
    COUNTERS = ("transitions", "updates", "episodes", "best", "safest", "next_eval",
                "next_checkpoint", "next_log")  # fmt: skip

    def __init__(self, folder: Path, settings: TrainSettings | None = None) -> None:
        """Start a new run in `folder`, or go on with the one already there."""
        self.folder = folder
        self.settings = s = open_run(folder, settings)
        if s.jax is None or s.algorithm != "sac":
            raise SettingsError("the GPU trainer trains SAC, with `jax` settings")
        if s.safety is not None or s.demos:
            raise SettingsError("the GPU trainer has no safety brake or demos yet")
        self.car = Car.builtin(s.car)
        self.eval_tracks = exam_tracks(s)
        roads = training_tracks(s).tracks
        self.env = GpuEnv(self.car, roads, s.env, s.jax.cars, s.seed, s.jax.moving_start)
        self.loop = Loop(self.env, s, s.jax)
        self.steps_per_call = s.jax.cars * s.jax.steps_per_call
        self.player = self._make_player()

        self.curriculum: Curriculum | None = None
        if s.generalist.enabled:
            self.curriculum = Curriculum(s.generalist, s.env.rewards, s.env.drift, s.sac.gamma)
            self.curriculum.stage = goals.jax_stage(self.curriculum.stage)
        stage = self.curriculum.stage if self.curriculum else None
        self.carry = self.loop.start(jax.random.key(s.seed), stage)
        self._call = jax.jit(self.loop.call, donate_argnums=0)

        self.transitions = self.updates = self.episodes = 0
        self.best = -np.inf
        self.safest = (-np.inf, 0.0)
        self.next_eval, self.next_checkpoint = s.eval_every, s.checkpoint_every
        self.next_log = s.log_every
        self.examiner = ThreadPoolExecutor(max_workers=1)
        self.exam: Future[EvalResult] | None = None  # the one being taken
        checkpoint = last_checkpoint(folder)
        if checkpoint is not None:
            self._resume(checkpoint)
        elif s.init_from is not None:
            self.carry["sac"] = networks_of(s.init_from, self.carry, self.player)
            if "average" in self.carry:
                self.carry["average"] = jax.tree.map(jnp.copy, self.carry["sac"].actor)
            log.info("starting from the networks of %s", s.init_from)

    def _make_player(self) -> keras_sac.SAC:
        """The ordinary SAC driver, which takes the exams with the weights trained here and is
        what the app loads."""
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")  # JAX has reserved the GPU's memory
        settings = self.settings.sac.replace(batch_size=1, replay_size=1)
        return keras_sac.SAC(self.loop.senses, self.env.context_size, settings)

    # --- the loop ---

    def run(self) -> None:
        s = self.settings
        self.started, self.started_at = time.perf_counter(), self.transitions
        drives = np.zeros(4)  # since the last log: how many ended, laps, crashes, reward
        learned = np.full(len(self.loop.learned), np.nan)
        while self.transitions < s.transitions:
            self.carry, out = self._call(self.carry)
            out = np.asarray(out)
            drives += out[:4]
            if not np.isnan(out[4]):
                learned = out[4:]
                self.updates += self.loop.updates_per_call
            self.transitions += self.steps_per_call
            self.episodes += int(out[0])
            if self.transitions >= self.next_log:
                self._log(drives, learned)
                drives[:] = 0
                self.next_log = next_after(self.transitions, self.next_log, s.log_every)
            if self.exam is not None and self.exam.done():
                self._finish_exam()
            if self.transitions >= self.next_eval:
                self._start_exam()
                self.next_eval = next_after(self.transitions, self.next_eval, s.eval_every)
            if self.transitions >= self.next_checkpoint:
                self.checkpoint()
                self.next_checkpoint = next_after(
                    self.transitions, self.next_checkpoint, s.checkpoint_every
                )
        self._finish_exam()
        self.checkpoint()

    def _log(self, drives: np.ndarray, learned: np.ndarray) -> None:
        ended, laps, crashes, reward = drives
        ended = max(ended, 1)
        elapsed = time.perf_counter() - self.started
        row = {
            "transitions": self.transitions,
            "updates": self.updates,
            **({"stage": self.curriculum.stage} if self.curriculum else {}),
            "epsilon": 0.0,
            "per_second": round((self.transitions - self.started_at) / elapsed),
            "episodes": self.episodes,
            "return": round(reward / ended, 4),
            "laps": round(laps / ended, 4),
            "crash": round(crashes / ended, 4),
            **{k: round(float(v), 4) for k, v in zip(self.loop.learned, learned, strict=True)},
            "alpha": round(float(jnp.exp(self.carry["sac"].log_alpha)), 4),
        }
        add_row(self.folder / "train.csv", row)
        log.info(" ".join(f"{k}={v}" for k, v in row.items()))

    def _start_exam(self) -> None:
        """Send the driver, as it is now, to its exam."""
        self._finish_exam()  # one at a time
        actor = keras_weights(self.carry.get("average", self.carry["sac"].actor))
        memory = None
        if self.loop.memory is not None:
            memory = self.loop.memory.for_the_app(self.carry["memory"])
        self.exam = self.examiner.submit(self._take_exam, self.transitions, actor, memory)

    def _take_exam(
        self, transitions: int, actor: list[np.ndarray], memory: dict[str, np.ndarray] | None
    ) -> EvalResult:
        s = self.settings
        self.player.actor.set_weights(actor)
        driver: Any = self.player if memory is None else Remembering(self.player, memory)
        recorder = EvalRecorder() if s.keep_episodes else None
        result = evaluate(
            driver, self.car, self.eval_tracks, s.exam_env, s.eval_cars, s.seed, recorder=recorder
        )
        assert result is not None  # nothing stops it
        if recorder is not None:
            recorder.save(self.folder / "episodes" / f"{transitions}.npz")
        add_row(self.folder / "eval.csv", {"transitions": transitions, **result.as_row()})
        log.info("eval at %d: %s", transitions, result.as_row())
        score = result.score(s.best_by)
        if score > self.best:
            self.best = score
            self._save_driver("best.keras", memory)
        # the fewest crashes, a better score if equal: the one to pick when crashing matters most
        safety = (-result.crash_rate, score)
        if safety > self.safest:
            self.safest = safety
            self._save_driver("safest.keras", memory)
        return result

    def _finish_exam(self) -> None:
        """Wait for the exam being taken, if any. A good one can move the curriculum on."""
        if self.exam is None:
            return
        result, self.exam = self.exam.result(), None
        if self.curriculum is not None and self.curriculum.advance(result.laps):
            self.curriculum.stage = goals.jax_stage(self.curriculum.stage)
            self.carry["stage"] = jnp.asarray(self.curriculum.stage, jnp.int32)
            log.info("curriculum: on to stage %d, %s", self.curriculum.stage, self.curriculum.name)

    # --- saving ---

    def _save_driver(self, name: str, memory: dict[str, np.ndarray] | None) -> None:
        path = self.folder / name
        self.player.save_policy(path)
        if memory is not None:
            parts: dict[str, Any] = memory
            np.savez(memory_path(path), **parts)

    def checkpoint(self) -> None:
        with new_checkpoint(self.folder) as folder:
            write_state(folder, self.carry)
            counters = {name: getattr(self, name) for name in self.COUNTERS}
            (folder / "trainer.json").write_text(json.dumps(counters))

    def _resume(self, folder: Path) -> None:
        # the replay isn't saved, so it fills up again before learning goes on
        empty = jnp.zeros((), jnp.int32)
        self.carry = {**self.carry, **read_state(folder, self.carry), "next": empty,
                      "size": jnp.copy(empty)}  # fmt: skip
        for name, value in json.loads((folder / "trainer.json").read_text()).items():
            setattr(self, name, value)
        self.safest = (float(self.safest[0]), float(self.safest[1]))
        if self.curriculum is not None:
            self.curriculum.stage = int(self.carry["stage"])
        log.info("resumed %s at %d transitions", self.folder, self.transitions)
