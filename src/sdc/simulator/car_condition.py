"""What is different about each car: worn tyres, a weak motor, a fault that sets in mid-drive.

Three things can change a car:
- `randomise`: each drive starts with a slightly different car (heavier, less grip, ...)
- `disturbances`: something breaks during the drive (the steering starts to pull, ...)
- `tune`: someone moves a slider in the app
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdc.simulator.car import CarParams
from sdc.simulator.geometry import Array
from sdc.simulator.physics import DRIFT, GRIP, STOP_SPEED, Controls, drift_params, grip_params
from sdc.simulator.settings import EnvSettings

PULL, BRAKE_FAILURE, SENSITIVITY, HIDDEN = range(4)  # the kinds of fault
NEVER = np.iinfo(np.int32).max  # the step a fault that doesn't happen sets in at


@dataclass(frozen=True)
class Tuning:
    """Changes to the car made while it drives, as factors on its own numbers."""

    grip: float = 1.0  # tyre friction (drift physics only: the grip model can't slide)
    power: float = 1.0  # motor
    brakes: float = 1.0
    top_speed: float = 1.0  # above 1 the motor and brakes grow with it, and air drag shrinks
    pull: float = 0.0  # steering off-centre, -1 to 1, as if the wheels were misaligned


def onset_steps(s: EnvSettings) -> tuple[int, int]:
    """First and last step a fault can set in at; never the drive's first."""
    lo, hi = s.disturbances.start
    return max(1, round(lo * s.max_steps)), max(1, round(hi * s.max_steps))


def motion_inputs(s: EnvSettings) -> int:
    """How many motion readings follow the LiDAR in the observation."""
    return 3 if s.observation == "sim" else 4


class CarCondition:
    def __init__(self, params: CarParams, settings: EnvSettings, frame_size: int) -> None:
        self.s = settings
        self.tuning = Tuning()  # kept when cars start over
        self.looked_after: np.ndarray = np.zeros(settings.cars, dtype=bool)  # see look_after
        self.good_grip = 1.0
        self.grip_numbers = grip_params(params)
        self.drift_numbers = drift_params(params, settings.blend_speed)
        self.frame_size = frame_size
        self.like_new()

    def like_new(self) -> None:
        """Every car exactly as built."""
        n, s = self.s.cars, self.s
        self.factors: Array = np.ones((n, 4))  # on mass, grip, power, steering speed
        self.grip_physics: Array = np.tile(self.grip_numbers, (n, 1))
        self.drift_physics: Array = np.tile(self.drift_numbers, (n, 1))
        self.lidar_noise: Array = np.full(n, s.lidar.noise)
        self.imu_bias: Array = np.zeros((n, 3))  # turning, forward and sideways acceleration
        self.action_delays: np.ndarray = np.full(n, s.action_delay)
        self.observation_delays: np.ndarray = np.full(n, s.observation_delay)
        # faults: the step each kind sets in at, and how bad it is
        self.fault_at: np.ndarray = np.full((n, 4), NEVER, dtype=np.int64)
        self.pull: Array = np.zeros(n)
        self.brake_kept: Array = np.ones(n)  # share of the braking force left
        self.gain: Array = np.ones((n, 2))  # on steering and throttle
        self.hidden: np.ndarray = np.zeros((n, self.frame_size), dtype=bool)  # dead sensors

    def new_drive(self, mask: np.ndarray, rng: np.random.Generator) -> None:
        """Draw a new condition for the masked cars."""
        if self.s.randomise.active:
            self._randomise(mask, rng)
        if self.s.disturbances.active:
            self._draw_faults(mask, rng)
        cared = mask & self.looked_after
        self.factors[cared] = (1.0, self.good_grip, 1.0, 1.0)
        self.fault_at[cared] = NEVER
        if self.s.randomise.active or self.tuning != Tuning() or cared.any():
            self._set_physics(mask)

    def look_after(self, car: int, on: bool, grip: float, rng: np.random.Generator) -> None:
        """Give one car good tyres (`grip` times its own) and no faults, now and in every later
        drive; slippery patches don't bother it either. Off: it gets what the others get."""
        self.looked_after[car], self.good_grip = on, grip
        this = np.arange(self.s.cars) == car
        self.factors[this] = 1.0
        self.new_drive(this, rng)
        self._set_physics(this)

    def tune(self, tuning: Tuning) -> None:
        self.tuning = tuning
        self._set_physics(np.ones(self.s.cars, dtype=bool))

    def _set_physics(self, mask: np.ndarray) -> None:
        """The masked cars' physics numbers: as built, times their factors and the tuning."""
        t, k = self.tuning, int(mask.sum())
        mass, grip, power, steer_speed = self.factors[mask].T

        faster = max(t.top_speed, 1.0)
        numbers = np.tile(self.grip_numbers, (k, 1))
        numbers[:, GRIP["max_speed"]] *= t.top_speed
        numbers[:, GRIP["drag"]] /= faster
        numbers[:, GRIP["max_steer_rate"]] *= steer_speed
        numbers[:, GRIP["max_accel"]] *= power * t.power * faster
        numbers[:, GRIP["max_brake"]] *= power * t.brakes * faster
        self.grip_physics[mask] = numbers

        numbers = np.tile(self.drift_numbers, (k, 1))
        numbers[:, DRIFT["mass"]] *= mass
        numbers[:, DRIFT["yaw_inertia"]] *= mass
        numbers[:, DRIFT["mu"]] *= grip * t.grip
        numbers[:, DRIFT["max_steer_rate"]] *= steer_speed
        numbers[:, DRIFT["max_speed"]] *= t.top_speed
        numbers[:, DRIFT["drag"]] /= faster
        numbers[:, DRIFT["max_accel"]] *= power * t.power * faster
        numbers[:, DRIFT["max_brake"]] *= power * t.brakes * faster
        self.drift_physics[mask] = numbers

    def _randomise(self, mask: np.ndarray, rng: np.random.Generator) -> None:
        s, r, k = self.s, self.s.randomise, int(mask.sum())
        ranges = (r.mass, r.grip, r.power, r.steer_rate)
        self.factors[mask] = np.column_stack([rng.uniform(*lo_hi, k) for lo_hi in ranges])
        if r.lidar_noise is not None:
            self.lidar_noise[mask] = rng.uniform(*r.lidar_noise, k)
        if r.imu_bias > 0:
            self.imu_bias[mask] = r.imu_bias * rng.standard_normal((k, 3))
        extra = rng.integers(0, r.extra_action_delay + 1, k)
        self.action_delays[mask] = s.action_delay + extra
        extra = rng.integers(0, r.extra_observation_delay + 1, k)
        self.observation_delays[mask] = s.observation_delay + extra

    def _draw_faults(self, mask: np.ndarray, rng: np.random.Generator) -> None:
        """Which faults the masked cars get this drive, when, and how bad."""
        s, d, k = self.s, self.s.disturbances, int(mask.sum())
        first, last = onset_steps(s)
        at = rng.integers(first, last + 1, (k, 4))
        happens = rng.random((k, 4)) < [d.pull, d.brake_failure, d.sensitivity, d.hidden]
        self.fault_at[mask] = np.where(happens, at, NEVER)
        self.pull[mask] = rng.uniform(*d.pull_size, k) * rng.choice([-1.0, 1.0], k)
        self.brake_kept[mask] = rng.uniform(*d.brake_kept, k)
        self.gain[mask] = np.column_stack(
            [rng.uniform(*d.steer_gain, k), rng.uniform(*d.throttle_gain, k)]
        )
        # dead sensors: a random share of the LiDAR beams, and maybe all the motion readings
        beams = s.lidar.beams
        share = rng.uniform(*d.hidden_beams, k)
        order = rng.random((k, beams)).argsort(axis=1).argsort(axis=1)
        hidden = np.zeros((k, self.frame_size), dtype=bool)
        hidden[:, :beams] = order < np.round(share * beams)[:, None]
        hidden[:, beams : beams + motion_inputs(s)] = (rng.random(k) < d.hidden_motion)[:, None]
        self.hidden[mask] = hidden

    def spoil(self, controls: Controls, steps: np.ndarray, speed: Array) -> None:
        """What reaches the wheels, in place: the driver's controls after faults and tuning."""
        c = controls
        if self.s.disturbances.active:
            on = steps[:, None] >= self.fault_at
            gain = np.where(on[:, SENSITIVITY, None], self.gain, 1.0)
            pull = np.where(on[:, PULL], self.pull, 0.0)
            c.steer[:] = np.clip(c.steer * gain[:, 0] + pull, -1, 1)
            c.throttle[:] = np.clip(c.throttle * gain[:, 1], -1, 1)
            kept = np.where(on[:, BRAKE_FAILURE], self.brake_kept, 1.0)
            braking = (c.throttle < 0) & (speed > STOP_SPEED)
            c.throttle[:] = np.where(braking, c.throttle * kept, c.throttle)
            c.handbrake[:] = c.handbrake * kept
        if self.tuning.pull:
            c.steer[:] = np.clip(c.steer + self.tuning.pull, -1, 1)

    def dead_sensors(self, steps: np.ndarray) -> np.ndarray:
        """Which inputs read zero right now, (cars, frame_size)."""
        return self.hidden & (steps >= self.fault_at[:, HIDDEN])[:, None]
