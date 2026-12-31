"""Training on an ordinary computer. (gpu/trainer.py does the same on a GPU, much faster.)

The loop in `run` is the whole idea: the driver chooses an action for every car, the cars move,
the driver remembers what happened, and learns from what it remembers. Every so often it takes
an exam, and the best driver so far is saved.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, astuple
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
from sdc.simulator.rewards import RewardWeights
from sdc.simulator.safety_brake import guard
from sdc.simulator.track import Track
from sdc.training.demos import load_demos
from sdc.training.evaluate import CRASHES, EvalResult, evaluate
from sdc.training.goals import Curriculum
from sdc.training.library import EvalRecorder, laps_of_best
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
FEW_TRIES = 5  # too few to say how much of a track is solved
MOST_EXAMS = 4
WATCHED = 4.0  # times real time, for an exam that someone asked to see

Report = Callable[[str, dict[str, Any]], None]
# what someone changed while it trains: ("car", (tuning, whether the tyres can slide)),
# ("tracks", the settings that say what to practise on), ("steps", how long to train),
# ("next track", None), ("exam", None), ("exam every", steps) or ("rewards", RewardWeights)
Change = tuple[str, Any]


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


def drop_rows_after(path: Path, transitions: int) -> None:
    if not path.exists():
        return
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    kept = rows[:1] + [r for r in rows[1:] if r and float(r[0]) <= transitions]
    if len(kept) < len(rows):
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(kept)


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
        self.tries: deque[bool] = deque(maxlen=max(DRIVES_TO_JUDGE, cars))
        self.lapped = np.zeros(cars, dtype=bool)  # in the drive still going
        self.clear()

    def clear(self) -> None:
        self.recent: dict[str, list[float]] = {"return": [], "laps": [], "crash": []}

    def add(self, out: Step, track_length: float) -> None:
        self.running += out.reward
        done = out.terminated | out.truncated
        # a try counts as soon as it makes the lap: good drives take a minute to end
        first_lap = (out.episode_progress >= track_length) & ~self.lapped
        self.tries.extend([True] * int(first_lap.sum()))
        self.lapped |= first_lap
        self.tries.extend([False] * int((done & ~self.lapped).sum()))
        self.lapped[done] = False
        for i in np.flatnonzero(done):
            self.recent["return"].append(self.running[i])
            laps = out.episode_progress[i] / track_length
            self.recent["laps"].append(laps)
            self.last_laps.append(laps)
            self.recent["crash"].append(float(out.end[i] in CRASHES))
        self.running[done] = 0.0

    def restart(self, new_track: bool) -> None:
        """Every car starts again, maybe on another track."""
        self.running[:], self.lapped[:] = 0.0, False
        if new_track:
            self.tries.clear()

    def cleared(self) -> float | None:
        """The share of the last tries on this track that made it all the way round."""
        return float(np.mean(self.tries)) if len(self.tries) >= FEW_TRIES else None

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
        self.best_laps: float | None = None  # what the best driver did in its exam
        self.best_at: int | None = None  # transitions
        self.best_car: list[float] | None = None  # the car it was driven with
        self.episodes = 0
        self.progress = Progress(self.env.n)
        self.report: Report = lambda kind, data: None
        self._shown_track: Track | None = None
        self._shown_at = 0.0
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
        self.weights = lambda n: np.tile(self.env.weights, (n, 1))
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
        changes: Callable[[], Iterable[Change]] = tuple,
        hurry: Callable[[], bool] | None = None,
    ) -> None:
        """Train until `transitions` or `stop()`.

        `report(kind, data)` tells the app what is going on: "start", "track", "frame" (where
        the cars are), "log", "eval" and "done". `pace()` is how many times real time to run
        at, 0 for as fast as possible. `changes()` is what was changed since the last step.

        With `hurry` it takes one more exam before it saves, unless `hurry()` says to skip it.
        """
        s = self.settings
        self.report = report or (lambda kind, data: None)
        self._show_start()
        self.started, self.started_at = time.perf_counter(), self.transitions
        self.progress = Progress(self.env.n)
        self.stats = dict.fromkeys(self.agent.STATS, float("nan"))
        self.updates_owed = 0.0
        self.exams_here = 0  # since practice moved to this track
        self.examined_at = -1  # transitions
        skip = hurry or stop
        throttle = Throttle(self.env.agent_dt)
        obs, context = self.env.reset(), self.env.context

        while self.transitions < self.settings.transitions and not stop():
            for kind, value in changes():
                if kind == "car":
                    self._change_car(*value)
                elif kind == "steps":
                    self.keep_settings(transitions=value)
                    self.report("goal", {"goal": value})
                elif kind == "exam":
                    self._evaluate(skip, pace, WATCHED)
                elif kind == "exam every":
                    self.keep_settings(eval_every=value)
                    self.next_eval = self.transitions + value
                elif kind == "rewards":
                    self._change_goal(value)
                elif kind == "next track":
                    obs = self._change_track(self._another_track())
                else:
                    obs = self._practise_on(value)
                context = self.env.context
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
                if self.settings.new_track == "lap" and self.progress.can_lap():
                    obs, context = self._change_track(), self.env.context
            if self.transitions >= self.next_eval:
                if self._evaluate(skip) is None:
                    break  # stopped in the middle: it's done again after a resume
                self.next_eval += self.settings.eval_every
                self.exams_here += 1
                when = self.settings.new_track
                stay = when == "stay" or (when == "lap" and self.exams_here < MOST_EXAMS)
                obs = self._change_track(self.env.track if stay else None)
                context = self.env.context
            if self.transitions >= self.next_checkpoint:
                self.checkpoint()
                self.next_checkpoint += s.checkpoint_every

        unseen = self.transitions not in (self.examined_at, self.started_at)
        if hurry is not None and unseen and not hurry():
            self._evaluate(hurry, pace, WATCHED)
        self.report("saving", {})
        if self.best == -np.inf and (self.folder / "best.keras").exists():
            # the goal changed since the last exam: that driver learned something else
            self.agent.save_policy(self.folder / "best.keras")
        self.checkpoint()
        self.report("done", {"transitions": self.transitions})

    def _change_car(self, tuning: Tuning, slides: bool) -> None:
        """The driver isn't told: it has to notice, and learn to drive this car too."""
        self.env.tune(tuning)
        if slides != self.env.settings.drift:
            self.env.settings = self.env.settings.replace(drift=slides)
            self.env.car_drift[:] = slides
            self.keep_settings(env=self.settings.env.replace(drift=slides))

    def _change_goal(self, rewards: RewardWeights) -> None:
        """Reward something else from now on. What it remembers counts too: the parts of each
        reward are kept apart, so old drives are judged by the new goal."""
        if rewards == self.settings.env.rewards:
            return
        # the most laps isn't what every goal is about
        self.keep_settings(env=self.settings.env.replace(rewards=rewards), best_by="return")
        self.env.set_rewards(rewards)
        if self.curriculum is not None:
            self.curriculum.base = rewards.vector()
        self.progress.running[:] = 0.0
        self.best, self.best_laps, self.best_at = (
            -np.inf,
            None,
            None,
        )  # scores for two goals can't be compared
        self._save_best()

    def _save_best(self) -> None:
        (self.folder / "best.json").write_text(json.dumps(self._best()))

    def _best(self) -> dict[str, Any]:
        return {
            "best": self.best,
            "best_laps": self.best_laps,
            "best_at": self.best_at,
            "best_car": self.best_car,
        }

    def _practise_on(self, tracks: dict[str, Any]) -> np.ndarray:
        self.keep_settings(**tracks)
        self.pool = self.env.tracks = training_tracks(self.settings)
        return self._change_track()

    def keep_settings(self, **changes: Any) -> None:
        """Saved too, so that the driver is shown later in the car it learned with."""
        self.settings = self.settings.replace(**changes)
        new = self.folder / "settings.new"
        self.settings.save(new)
        new.replace(self.folder / "settings.json")  # whole, or not at all

    def _change_track(self, track: Track | None = None) -> np.ndarray:
        """Start every car on `track`, or on another one from the pool."""
        if track is None:
            self.exams_here = 0
            self.progress.last_laps.clear()
            if self.settings.new_track == "lap":
                track = self._another_track()
        before = self.env.track
        obs = self.env.reset(track=track)
        self.progress.restart(self.env.track is not before)
        if self.env.track is not before:
            self.report("moved", {})
        return obs

    def _another_track(self) -> Track | None:
        """One it isn't on now; None if there is just one."""
        others = [t for t in self.pool.tracks if t is not self.env.track]
        return others[int(self.env.rng.integers(len(others)))] if others else None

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

    def _evaluate(
        self,
        stop: Callable[[], bool] = lambda: False,
        pace: Callable[[], float] | None = None,
        speed: float = 0.0,
    ) -> EvalResult | None:
        """The exam. None if it was stopped halfway. `speed` as in `run`; `pace` is only asked
        so that it waits while the app is paused."""
        s = self.settings
        throttle = Throttle(self.env.agent_dt)

        def watch(env: BatchedEnv) -> None:
            if pace is not None:
                pace()
            self._show_cars(watching=speed > 0, exam=env)
            throttle.wait(speed)

        recorder = EvalRecorder() if s.keep_episodes else None
        result = evaluate(
            self.agent,
            self.car,
            self.eval_tracks,
            s.exam_env.replace(drift=self.env.settings.drift),
            s.eval_cars,
            s.seed,
            stop,
            recorder,
            s.safety,
            self.env.condition.tuning,
            watch=watch,
        )
        if result is None:
            return None
        if recorder is not None:
            recorder.save(self.folder / "episodes" / f"{self.transitions}.npz")
        self.examined_at = self.transitions
        row = {"transitions": self.transitions, **result.as_row()}
        add_row(self.folder / "eval.csv", row)
        log.info("eval at %d: %s", self.transitions, result.as_row())
        score = result.score(self.settings.best_by)
        car = [float(v) for v in (*astuple(self.env.condition.tuning), self.env.settings.drift)]
        if self.best_car is not None and car != self.best_car:
            self.best = -np.inf  # that was with another car: the two can't be compared
        self.best_car = car
        if score > self.best:
            self.best, self.best_laps, self.best_at = score, result.laps, self.transitions
            self.agent.save_policy(self.folder / "best.keras")
            self._save_best()
        if self.curriculum is not None and self.curriculum.advance(result.laps):
            log.info("curriculum: on to stage %d, %s", self.curriculum.stage, self.curriculum.name)
        self.report("eval", {**row, "best_laps": self.best_laps})
        return result

    # --- showing it in the app ---

    def _show_start(self) -> None:
        lidar = self.env.senses.lidar
        goal = self.settings.transitions
        self.report("start", {"angles": lidar.angles, "mount": lidar.mount, "goal": goal})

    def _show_cars(self, watching: bool, exam: BatchedEnv | None = None) -> None:
        """Where the cars are: every step if someone is watching, else twenty times a second."""
        env = exam or self.env
        st = env.state
        if env.track is not self._shown_track:
            self._shown_track = env.track
            self.report("track", {"spec": env.track.spec, "testing": exam is not None})
        if not watching and time.perf_counter() - self._shown_at <= 0.05:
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
            "cleared": self.progress.cleared(),
            "testing": exam is not None,
        }
        self.report("frame", frame)

    # --- saving ---

    def checkpoint(self) -> None:
        """Save everything needed to go on later."""
        state: dict[str, Any] = {
            **self._best(),
            "episodes": self.episodes,
            "next_eval": self.next_eval,
            "next_checkpoint": self.next_checkpoint,
            "next_log": self.next_log,
            "env_rng": self.env.rng.bit_generator.state,
            "tuning": asdict(self.env.condition.tuning),
        }
        if self.curriculum is not None:
            state["stage"] = self.curriculum.stage
        with new_checkpoint(self.folder) as folder:
            self.agent.save_state(folder, replay=self.settings.keep_replay)
            (folder / "trainer.json").write_text(json.dumps(state))

    def _resume(self, folder: Path) -> None:
        self.agent.load_state(folder)
        state = json.loads((folder / "trainer.json").read_text())
        best = state
        if (self.folder / "best.json").exists():  # newer than the checkpoint after a crash
            best = json.loads((self.folder / "best.json").read_text())
        self.best, self.best_car = best["best"], best.get("best_car")
        self.best_at = best.get("best_at")
        self.best_laps = laps_of_best(best, self.settings.best_by)
        self.env.tune(Tuning(**state.get("tuning", {})))
        for name in ("train.csv", "eval.csv"):  # what came after is driven again
            drop_rows_after(self.folder / name, self.transitions)
        self.episodes = state.get("episodes", 0)  # runs saved before this was kept
        self.next_eval = state["next_eval"]
        self.next_checkpoint = state["next_checkpoint"]
        self.next_log = state["next_log"]
        self.env.rng.bit_generator.state = state["env_rng"]
        if self.curriculum is not None:
            self.curriculum.stage = state.get("stage", self.curriculum.stage)
        log.info("resumed %s at %d transitions", self.folder, self.transitions)
