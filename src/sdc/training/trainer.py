"""Training on an ordinary computer. (gpu/trainer.py does the same on a GPU, much faster.)

The loop in `run` is the whole idea: the driver chooses an action for every car, the cars move,
the driver remembers what happened, and learns from what it remembers. Every so often it takes
an exam, and the best driver so far is saved.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from sdc.drivers.base import Transitions
from sdc.drivers.ddqn import DDQN
from sdc.drivers.sac import SAC
from sdc.settings import SettingsError
from sdc.simulator.car import Car
from sdc.simulator.car_condition import Tuning
from sdc.simulator.env import DISCRETE_ACTIONS, BatchedEnv, Step
from sdc.simulator.safety_brake import guard
from sdc.simulator.track import Track
from sdc.training.demos import load_demos
from sdc.training.evaluate import CRASHES, EvalResult, evaluate
from sdc.training.goals import Curriculum
from sdc.training.library import EvalRecorder
from sdc.training.run_folder import (
    add_row,
    exam_tracks,
    last_checkpoint,
    new_checkpoint,
    open_run,
    run_to_start_from,
    training_tracks,
)
from sdc.training.settings import TrainSettings

log = logging.getLogger(__name__)

# with `new_track` "lap": a track is learnt when this many drives average a lap, and one that
# stays too hard is left after so many exams
DRIVES_TO_JUDGE = 20
MOST_EXAMS = 4

Report = Callable[[str, dict[str, Any]], None]


class Throttle:
    """Holds a loop of fixed simulated steps to `speed` times real time (0 = don't wait)."""

    BEHIND = 0.5  # seconds; further behind than this we start counting again, no catch-up burst

    def __init__(self, step_seconds: float) -> None:
        self.step = step_seconds
        self.speed = 0.0
        self.start, self.simulated = 0.0, 0.0

    def wait(self, speed: float, sleep: Callable[[float], None] = time.sleep) -> None:
        now = time.perf_counter()
        if speed <= 0:
            self.speed = 0.0
            return
        if speed != self.speed:
            self.speed, self.start, self.simulated = speed, now, 0.0
        self.simulated += self.step
        ahead = self.start + self.simulated / speed - now
        if ahead > 0:
            sleep(ahead)
        elif ahead < -self.BEHIND:
            self.start, self.simulated = now, 0.0


def make_agent(s: TrainSettings, obs_size: int, context_size: int) -> DDQN | SAC:
    if s.algorithm == "sac":
        return SAC(obs_size, context_size, s.sac, s.seed)
    return DDQN(obs_size, context_size, len(DISCRETE_ACTIONS), s.agent, s.seed)


def warm_start(agent: DDQN | SAC, name: str) -> None:
    """Start `agent` from what the run `name` learnt: its checkpoint, else its best driver."""
    folder = run_to_start_from(name)
    saved = "actor.weights.h5" if isinstance(agent, SAC) else "online.weights.h5"
    if (folder / "checkpoint" / saved).exists():
        agent.warm_start(folder / "checkpoint")
        log.info("starting from the checkpoint of %s", name)
    elif (folder / "best.keras").exists():
        agent.load_policy(folder / "best.keras")
        log.info("starting from the best policy of %s", name)
    else:
        raise SettingsError(f"init_from: {name!r} has no {agent.__class__.__name__} to start from")


class Progress:
    """How the drives since the last log line went."""

    def __init__(self, cars: int) -> None:
        self.running = np.zeros(cars)  # reward so far in the drives still going
        self.last_laps: deque[float] = deque(maxlen=DRIVES_TO_JUDGE)
        self.clear()

    def clear(self) -> None:
        self.recent: dict[str, list[float]] = {"return": [], "laps": [], "crash": []}

    def add(self, out: Step, track_length: float) -> None:
        self.running += out.reward
        done = out.terminated | out.truncated
        for i in np.flatnonzero(done):
            self.recent["return"].append(self.running[i])
            laps = out.episode_progress[i] / track_length
            self.recent["laps"].append(laps)
            self.last_laps.append(laps)
            self.recent["crash"].append(float(out.end[i] in CRASHES))
        self.running[done] = 0.0

    def can_lap(self) -> bool:
        """The last drives made a full lap on average."""
        return len(self.last_laps) == DRIVES_TO_JUDGE and float(np.mean(self.last_laps)) >= 1

    def means(self) -> dict[str, Any]:
        return {k: round(float(np.mean(v)), 4) if v else "" for k, v in self.recent.items()}


class Trainer:
    def __init__(self, folder: Path, settings: TrainSettings | None = None) -> None:
        """Start a new run in `folder`, or go on with the one already there."""
        self.folder = folder
        self.settings = s = open_run(folder, settings)
        self.car = Car.builtin(s.car)
        self.pool = training_tracks(s)
        self.eval_tracks = exam_tracks(s)
        self.env = BatchedEnv(self.car, self.pool, s.env, seed=s.seed)
        self.agent = make_agent(s, self.env.obs_size, self.env.context_size)
        self.curriculum: Curriculum | None = None
        self._set_goal()
        self.best = -np.inf
        self.episodes = 0
        self.report: Report = lambda kind, data: None
        self.next_eval = s.eval_every
        self.next_checkpoint = s.checkpoint_every
        self.next_log = s.log_every
        checkpoint = last_checkpoint(folder)
        if checkpoint is not None:
            self._resume(checkpoint)
            return
        if s.init_from is not None:
            warm_start(self.agent, s.init_from)
        if s.demos:
            demos = load_demos(s.demos, self.env.obs_size, self.env.context_size)
            self.agent.remember_demos(demos)
            log.info("added %d demonstration steps", len(demos.action))

    def _set_goal(self) -> None:
        """What the driver is rewarded for: the run's own weights, or with a generalist
        different ones for each drive (goals.py)."""
        s = self.settings
        fixed = s.env.rewards.vector()
        self.weights = lambda n: np.tile(fixed, (n, 1))
        if s.generalist.enabled:
            curriculum = Curriculum(s.generalist, s.env.rewards, s.env.drift, s.learner.gamma)
            self.curriculum = curriculum
            self.env.sampler = curriculum.episode
            rng = np.random.default_rng(s.seed + 20_000)
            self.weights = lambda n: curriculum.relabel(rng, n)

    @property
    def transitions(self) -> int:
        return self.agent.transitions

    @property
    def exploration(self) -> float:
        """DDQN's epsilon; SAC explores through its own randomness, shown as 0."""
        return self.agent.epsilon if isinstance(self.agent, DDQN) else 0.0

    # --- the loop ---

    def run(
        self,
        stop: Callable[[], bool] = lambda: False,
        report: Report | None = None,
        pace: Callable[[], float] | None = None,
        top_speed: Callable[[], float] = lambda: 1.0,
    ) -> None:
        """Train until `transitions` or `stop()`.

        `report(kind, data)` tells the app what is going on: "start", "track", "frame" (where
        the cars are), "log", "eval" and "done". `pace()` is how many times real time to run
        at, 0 for as fast as possible. `top_speed()` is what the car's top speed is multiplied by;
        it can change on the way.
        """
        s = self.settings
        self.report = report or (lambda kind, data: None)
        self._show_start()
        self.started, self.started_at = time.perf_counter(), self.transitions
        self.progress = Progress(self.env.n)
        self.stats = dict.fromkeys(self.agent.STATS, float("nan"))
        self.updates_owed = 0.0
        self.exams_here = 0  # since practice moved to this track
        throttle = Throttle(self.env.agent_dt)
        obs, context = self.env.reset(), self.env.context

        while self.transitions < s.transitions and not stop():
            if top_speed() != self.env.condition.tuning.top_speed:
                self.env.tune(Tuning(top_speed=top_speed()))
            action = self.agent.choose_action(obs, context)
            controls = self.agent.to_controls(action)
            if s.safety is not None:
                controls = guard(self.env, controls, s.safety)[0]
            out = self.env.step(controls)

            speed = pace() if pace is not None else 0.0
            if report is not None:
                self._show_cars(watching=speed > 0)
            throttle.wait(speed)

            self.agent.remember(self._what_happened(obs, context, action, out))
            self.progress.add(out, self.env.track.length)
            done = out.terminated | out.truncated
            self.episodes += int(done.sum())
            obs = out.obs
            if done.any():
                context = self.env.context  # a new drive may have another goal
            self._learn()

            if self.transitions >= self.next_log:
                self._log()
                self.next_log += s.log_every
                if s.new_track == "lap" and self.progress.can_lap():
                    obs, context = self._change_track(), self.env.context
            if self.transitions >= self.next_eval:
                if self._evaluate(stop) is None:
                    break  # stopped in the middle: it's done again after a resume
                self.next_eval += s.eval_every
                self.exams_here += 1
                stay = s.new_track == "lap" and self.exams_here < MOST_EXAMS
                obs = self._change_track(self.env.track if stay else None)
                context = self.env.context
            if self.transitions >= self.next_checkpoint:
                self.checkpoint()
                self.next_checkpoint += s.checkpoint_every

        self.checkpoint()
        self.report("done", {"transitions": self.transitions})

    def _change_track(self, track: Track | None = None) -> np.ndarray:
        """Start every car on `track`, or on another one from the pool."""
        if track is None:
            self.exams_here = 0
            self.progress.last_laps.clear()
            others = [t for t in self.pool.tracks if t is not self.env.track]
            if self.settings.new_track == "lap" and others:
                track = others[int(self.env.rng.integers(len(others)))]
        self.progress.running[:] = 0.0
        return self.env.reset(track=track)

    def _what_happened(
        self, obs: np.ndarray, context: np.ndarray, action: np.ndarray, out: Step
    ) -> Transitions:
        done = out.terminated | out.truncated
        next_obs = np.where(done[:, None], out.final_obs, out.obs)
        return Transitions(obs, context, action, out.terms, next_obs, out.terminated, out.truncated)

    def _learn(self) -> None:
        """`replay_ratio` updates for every step driven, once there is enough to learn from."""
        if not self.agent.ready():
            return
        self.updates_owed += self.env.n * self.settings.learner.replay_ratio
        steps = int(self.updates_owed)
        if steps >= 1:
            self.stats = self.agent.learn(self.weights, steps)
            self.updates_owed -= steps

    def _log(self) -> None:
        elapsed = time.perf_counter() - self.started
        row = {
            "transitions": self.transitions,
            "updates": self.agent.updates,
            **({"stage": self.curriculum.stage} if self.curriculum else {}),
            "epsilon": round(self.exploration, 4),
            "per_second": round((self.transitions - self.started_at) / elapsed),
            "episodes": self.episodes,
            **self.progress.means(),
            **{k: round(v, 4) for k, v in self.stats.items()},
        }
        self.progress.clear()
        add_row(self.folder / "train.csv", row)
        self.report("log", row)
        log.info(" ".join(f"{k}={v}" for k, v in row.items()))

    def _evaluate(self, stop: Callable[[], bool] = lambda: False) -> EvalResult | None:
        """The exam. None if it was stopped halfway."""
        s = self.settings
        recorder = EvalRecorder() if s.keep_episodes else None
        result = evaluate(
            self.agent,
            self.car,
            self.eval_tracks,
            s.exam_env,
            s.eval_cars,
            s.seed,
            stop,
            recorder,
            s.safety,
            self.env.condition.tuning,
        )
        if result is None:
            return None
        if recorder is not None:
            recorder.save(self.folder / "episodes" / f"{self.transitions}.npz")
        row = {"transitions": self.transitions, **result.as_row()}
        add_row(self.folder / "eval.csv", row)
        log.info("eval at %d: %s", self.transitions, result.as_row())
        score = result.score(self.settings.best_by)
        if score > self.best:
            self.best = score
            self.agent.save_policy(self.folder / "best.keras")
        if self.curriculum is not None and self.curriculum.advance(result.laps):
            log.info("curriculum: on to stage %d, %s", self.curriculum.stage, self.curriculum.name)
        self.report("eval", {**row, "best": self.best})
        return result

    # --- showing it in the app ---

    def _show_start(self) -> None:
        lidar = self.env.senses.lidar
        goal = self.settings.transitions
        self.report("start", {"angles": lidar.angles, "mount": lidar.mount, "goal": goal})
        self._shown_track: Track | None = None
        self._shown_at = 0.0

    def _show_cars(self, watching: bool) -> None:
        """Where the cars are: every step if someone is watching, else ten times a second."""
        env, st = self.env, self.env.state
        if env.track is not self._shown_track:
            self._shown_track = env.track
            self.report("track", {"spec": env.track.spec})
        if not watching and time.perf_counter() - self._shown_at <= 0.1:
            return
        self._shown_at = time.perf_counter()
        frame = {
            "x": st.x.copy(),
            "y": st.y.copy(),
            "yaw": st.yaw.copy(),
            "vx": st.vx.copy(),
            "scan": env.exact_scan().astype(np.float32),
            "laps": env.travelled / env.track.length,
            "transitions": self.transitions,
            "episodes": self.episodes,
            "epsilon": self.exploration,
        }
        self.report("frame", frame)

    # --- saving ---

    def checkpoint(self) -> None:
        """Save everything needed to go on later."""
        state: dict[str, Any] = {
            "best": self.best,
            "episodes": self.episodes,
            "next_eval": self.next_eval,
            "next_checkpoint": self.next_checkpoint,
            "next_log": self.next_log,
            "env_rng": self.env.rng.bit_generator.state,
        }
        if self.curriculum is not None:
            state["stage"] = self.curriculum.stage
        with new_checkpoint(self.folder) as folder:
            self.agent.save_state(folder, replay=self.settings.keep_replay)
            (folder / "trainer.json").write_text(json.dumps(state))

    def _resume(self, folder: Path) -> None:
        self.agent.load_state(folder)
        state = json.loads((folder / "trainer.json").read_text())
        self.best = state["best"]
        self.episodes = state.get("episodes", 0)  # runs saved before this was kept
        self.next_eval = state["next_eval"]
        self.next_checkpoint = state["next_checkpoint"]
        self.next_log = state["next_log"]
        self.env.rng.bit_generator.state = state["env_rng"]
        if self.curriculum is not None:
            self.curriculum.stage = state.get("stage", self.curriculum.stage)
        log.info("resumed %s at %d transitions", self.folder, self.transitions)
