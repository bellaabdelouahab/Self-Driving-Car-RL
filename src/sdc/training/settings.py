"""Everything a training run can be told, saved with it as settings.json."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal

from sdc.drivers.ddqn import DDQNSettings
from sdc.drivers.memory import MemorySettings
from sdc.drivers.sac import SACSettings
from sdc.settings import Settings, SettingsError
from sdc.simulator.random_tracks import TrackGenSettings
from sdc.simulator.safety_brake import SafetySettings
from sdc.simulator.settings import EnvSettings
from sdc.training.goals import GeneralistSettings


@dataclass(frozen=True)
class GpuSettings(Settings):
    """Training on the GPU from end to end (src/sdc/gpu), SAC only."""

    SCHEMA: ClassVar[int] = 1

    cars: int = 1024
    steps_per_call: int = 16  # env steps compiled into one call, followed by their updates
    # the learning rate at the end of the run, reached on a cosine from sac.learning_rate;
    # None keeps it constant. Late in long runs a high rate keeps pushing speed up and
    # crashes follow, so it settles what was learnt instead
    final_learning_rate: float | None = None
    # judge an action by the mean of the two critics instead of the lower one, and forget old
    # gradients sooner: both help with few, large updates (arxiv.org/abs/2512.01996)
    average_critics: bool = False
    # share of the practice drives that begin on the move, at a random speed, angle and spin: a
    # driver that always starts from standing still sees only what it already knows to do
    moving_start: float = 0.0
    adam_beta2: float = 0.999
    # test and save a running average of the driver instead of how it is at that moment, which
    # changes a lot from one update to the next. The share of the average each update keeps:
    # 0.9999 averages over about 10,000 updates. 0 = off
    average_driver: float = 0.0
    # SAC pays a driver for acting at random, on every step. With a driver that has become precise
    # that turns into a cost of staying alive, and crashing gets cheaper. False = the critics
    # judge the real points only (arxiv.org/abs/2201.12434)
    entropy_reward: bool = True
    # begin a run with every car somewhere in the middle of its drive, so they don't all run out
    # of time in the same step and fill the replay with the same part of a drive
    spread_starts: bool = False

    def validate(self) -> None:
        if self.cars < 1 or self.steps_per_call < 1:
            raise SettingsError("jax: cars and steps_per_call must be positive")
        if self.final_learning_rate is not None and self.final_learning_rate <= 0:
            raise SettingsError("jax: final_learning_rate must be positive")
        if not 0 < self.adam_beta2 < 1:
            raise SettingsError("jax: adam_beta2 must be between 0 and 1")
        if not 0 <= self.moving_start <= 1:
            raise SettingsError("jax: moving_start must be between 0 and 1")
        if not 0 <= self.average_driver < 1:
            raise SettingsError("jax: average_driver must be at least 0 and below 1")


@dataclass(frozen=True)
class TrainSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    transitions: int = 1_000_000
    seed: int = 0
    car: str = "red"
    train_tracks: int = 32
    eval_tracks: int = 4  # generated with a different seed, never trained on
    eval_cars: int = 4  # per evaluation track, random start points and directions
    eval_every: int = 50_000
    # length of an evaluation drive; None = the training episodes'. Longer than those, laps
    # measure endurance instead of hitting the ceiling of speed x episode length
    eval_seconds: float | None = None
    # what makes a driver the best one of its run: laps, or its whole goal (the reward)
    best_by: Literal["laps", "return"] = "laps"
    # the safety brake (simulator/safety_brake.py) between the policy and the car, in training and
    # evaluation alike, so the policy learns to drive inside it; None = off
    safety: SafetySettings | None = None
    checkpoint_every: int = 100_000
    log_every: int = 10_000
    keep_replay: bool = True  # include the replay buffer in checkpoints
    keep_episodes: bool = True  # save every evaluation's drives for the library
    demos: tuple[str, ...] = ()  # recorded drives (see training/demos.py) put in replay first
    # saved tracks (names in the tracks folder, or paths) trained on with the generated ones;
    # with train_tracks 0, only these
    track_files: tuple[str, ...] = ()
    # when practice moves to another track: after every exam, once the driver can lap this one,
    # or only when asked to
    new_track: Literal["exam", "lap", "stay"] = "exam"
    # ddqn: 30 discrete actions; sac: continuous controls, the main driver
    algorithm: Literal["ddqn", "sac"] = "ddqn"
    # set: train on the GPU, SAC only (pip install sdc[jax])
    jax: GpuSettings | None = None
    # set: an LSTM memory beside the driver (drivers/memory.py); GPU trainer only
    memory: MemorySettings | None = None
    env: EnvSettings = field(default_factory=EnvSettings)
    agent: DDQNSettings = field(default_factory=DDQNSettings)
    sac: SACSettings = field(default_factory=SACSettings)
    tracks: TrackGenSettings = field(default_factory=TrackGenSettings)
    # one model for many settings (training/goals.py); off: everything as in `env`
    generalist: GeneralistSettings = field(default_factory=GeneralistSettings)
    # a run in the library whose networks (actor, critics, targets, alpha; not its counters or
    # replay) a new run starts from: its checkpoint, or just best.keras's actor without one.
    # Older, narrower networks get zero weights for the context columns added since
    init_from: str | None = None

    def validate(self) -> None:
        if min(self.transitions, self.eval_tracks, self.eval_cars) < 1:
            raise SettingsError("transitions, eval_tracks and eval_cars must be positive")
        if self.eval_seconds is not None and self.eval_seconds <= 0:
            raise SettingsError("eval_seconds must be positive")
        if self.train_tracks < 0 or self.train_tracks + len(self.track_files) < 1:
            raise SettingsError("need at least one training track")
        if self.new_track != "exam" and self.jax is not None:
            raise SettingsError("the GPU trainer drives all its tracks at once: no new_track")
        if min(self.eval_every, self.checkpoint_every, self.log_every) < 1:
            raise SettingsError("intervals must be positive")
        self.env.rewards.check_discount(self.learner.gamma)
        if self.init_from is not None and not self.init_from.strip():
            raise SettingsError("init_from must name a run")
        if self.memory is not None and (self.jax is None or self.init_from is not None):
            raise SettingsError("a driver with memory trains on the GPU, from scratch")

    @property
    def learner(self) -> DDQNSettings | SACSettings:
        """The settings of the agent this run trains."""
        return self.sac if self.algorithm == "sac" else self.agent

    @property
    def exam_env(self) -> EnvSettings:
        """The world of the exams: the training one, with `eval_seconds` long drives that start
        anywhere on the track, also when practice always starts from one place."""
        env = self.env.replace(random_start=True, both_directions=True)
        if self.eval_seconds is None:
            return env
        return env.replace(episode_seconds=self.eval_seconds)
