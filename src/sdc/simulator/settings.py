"""Every choice about the simulated world: how fast it runs, what the car sees and what can go
wrong."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from sdc.settings import Settings, SettingsError
from sdc.simulator.lidar import LidarSettings
from sdc.simulator.obstacles import ObstacleSettings
from sdc.simulator.rewards import DriftSettings, RewardWeights
from sdc.simulator.slippery_patches import SurfaceSettings


@dataclass(frozen=True)
class RandomiseSettings(Settings):
    """Every drive gets a slightly different car, so a driver learns to cope. Each number is a
    range of factors on the car's own; sensor noise and delays can vary too."""

    SCHEMA: ClassVar[int] = 1

    mass: tuple[float, float] = (1.0, 1.0)
    grip: tuple[float, float] = (1.0, 1.0)  # tyre friction
    power: tuple[float, float] = (1.0, 1.0)  # acceleration and braking
    steer_rate: tuple[float, float] = (1.0, 1.0)
    lidar_noise: tuple[float, float] | None = None  # None: the LiDAR's own setting
    extra_action_delay: int = 0  # up to this many steps on top of `action_delay`
    extra_observation_delay: int = 0
    # spread of each car's constant IMU offset (gyro and accelerometer), in observation units;
    # a real IMU reads a little off zero at rest, and differently on every unit
    imu_bias: float = 0.0
    # the drawn mass and grip go in the context; False leaves the policy to feel them
    told: bool = True

    def validate(self) -> None:
        for name in ("mass", "grip", "power", "steer_rate"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi:
                raise SettingsError(f"randomise.{name} must be 0 < low <= high")
        if self.lidar_noise is not None and not 0 <= self.lidar_noise[0] <= self.lidar_noise[1]:
            raise SettingsError("randomise.lidar_noise must be 0 <= low <= high")
        if self.extra_action_delay < 0 or self.extra_observation_delay < 0:
            raise SettingsError("extra delays can't be negative")
        if self.imu_bias < 0:
            raise SettingsError("randomise.imu_bias can't be negative")

    @property
    def active(self) -> bool:
        return self != RandomiseSettings()


@dataclass(frozen=True)
class DisturbanceSettings(Settings):
    """Faults that set in mid-episode and last to its end, so a policy has to notice that the
    car changed and adapt. Each kind happens in an episode with its own probability, from a
    random step in `start` (fractions of the episode). Nothing about them is in the
    observation or the context: the policy has to infer them from how the car responds.
    """

    SCHEMA: ClassVar[int] = 1

    start: tuple[float, float] = (0.1, 0.7)  # onset, as a fraction of episode_seconds
    # the steering is off-centre: this much is added to it, to one side or the other
    pull: float = 0.0
    pull_size: tuple[float, float] = (0.05, 0.25)
    # the brakes fade: braking (negative throttle while rolling forward, and the handbrake)
    # keeps only this fraction of its force
    brake_failure: float = 0.0
    brake_kept: tuple[float, float] = (0.2, 0.6)
    # the steering and throttle respond more or less than they should: factors on each
    sensitivity: float = 0.0
    steer_gain: tuple[float, float] = (0.6, 1.5)
    throttle_gain: tuple[float, float] = (0.6, 1.5)
    # sensor dropout: inputs read zero. The motion readings (speed, sideways speed, yaw rate,
    # and the accelerometer in the hardware observation) go with probability `hidden_motion`,
    # and a random share of the LiDAR beams in `hidden_beams`
    hidden: float = 0.0
    hidden_motion: float = 0.5
    hidden_beams: tuple[float, float] = (0.1, 0.5)

    def validate(self) -> None:
        if not 0 <= self.start[0] <= self.start[1] <= 1:
            raise SettingsError("disturbances.start must be 0 <= low <= high <= 1")
        for name in ("pull", "brake_failure", "sensitivity", "hidden", "hidden_motion"):
            if not 0 <= getattr(self, name) <= 1:
                raise SettingsError(f"disturbances.{name} is a probability, 0..1")
        ranges = {
            "pull_size": (0.0, 1.0),
            "brake_kept": (0.0, 1.0),
            "steer_gain": (0.0, math.inf),
            "throttle_gain": (0.0, math.inf),
            "hidden_beams": (0.0, 1.0),
        }
        for name, (low, high) in ranges.items():
            lo, hi = getattr(self, name)
            if not low <= lo <= hi <= high:
                raise SettingsError(f"disturbances.{name} must be {low} <= low <= high <= {high}")

    @property
    def active(self) -> bool:
        return max(self.pull, self.brake_failure, self.sensitivity, self.hidden) > 0


@dataclass(frozen=True)
class EnvSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    cars: int = 16
    physics_hz: int = 200
    agent_hz: int = 20
    episode_seconds: float = 60.0
    stall_seconds: float = 3.0
    stall_progress: float = 0.3  # metres of new progress that reset the stall timer
    drift: bool = False
    blend_speed: float = 1.5
    observation: Literal["sim", "hardware"] = "sim"
    # the driver also reads how fast the rear wheels spin, for cars with a `wheel_mass`
    feel_wheelspin: bool = False
    # tell the driver how it points along the road and how far off the middle it is. False =
    # it has only its sensors to work that out from
    told_road: bool = True
    action_delay: int = 0  # agent steps between choosing an action and it taking effect
    observation_delay: int = 0  # agent steps the observation lags behind the world
    # earlier observations added to each one, evenly spread over `history_seconds`, so the
    # policy can feel how the car responds (a slippery road, a fault) without being told
    history: int = 0
    history_seconds: float = 1.0
    # standard deviation of the noise on the speed, sideways speed and yaw rate readings
    # (wheel encoder and IMU), as a fraction of their full scale
    motion_noise: float = 0.0
    random_start: bool = True
    both_directions: bool = True
    collision_spacing: float = 0.02
    room: float = 0.4  # metres a comfortable driver keeps to a wall, for the "wall" reward
    lidar: LidarSettings = field(default_factory=LidarSettings)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    drift_reward: DriftSettings = field(default_factory=DriftSettings)
    randomise: RandomiseSettings = field(default_factory=RandomiseSettings)
    surface: SurfaceSettings = field(default_factory=SurfaceSettings)
    obstacles: ObstacleSettings = field(default_factory=ObstacleSettings)
    disturbances: DisturbanceSettings = field(default_factory=DisturbanceSettings)

    def validate(self) -> None:
        if self.cars < 1:
            raise SettingsError("need at least one car")
        if self.agent_hz <= 0 or self.physics_hz % self.agent_hz:
            raise SettingsError("physics_hz must be a multiple of agent_hz")
        if self.episode_seconds <= 0 or self.stall_seconds <= 0:
            raise SettingsError("episode_seconds and stall_seconds must be positive")
        if self.room <= 0:
            raise SettingsError("room must be positive")
        if self.action_delay < 0 or self.observation_delay < 0 or self.motion_noise < 0:
            raise SettingsError("delays and motion_noise can't be negative")
        if self.history < 0 or self.history_seconds <= 0:
            raise SettingsError("history can't be negative, history_seconds must be positive")

    @property
    def history_stride(self) -> int:
        """Agent steps between the observations in the history."""
        return max(1, round(self.history_seconds * self.agent_hz / max(self.history, 1)))

    @property
    def substeps(self) -> int:
        return self.physics_hz // self.agent_hz

    @property
    def max_steps(self) -> int:
        return round(self.episode_seconds * self.agent_hz)
