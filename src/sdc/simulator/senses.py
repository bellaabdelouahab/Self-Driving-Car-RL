"""What the driver sees: LiDAR distances, how the car is moving, and what it did last.

One frame per car holds, in this order: the LiDAR beams, the motion readings, the steering
angle, the last throttle and handbrake and, unless the settings imitate a real car's sensors,
how the car sits on the road. With `feel_wheelspin`, how much faster the rear wheels turn than
the car moves comes last. Everything is scaled to about -1..1.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from sdc.simulator.car import Car
from sdc.simulator.car_condition import CarCondition
from sdc.simulator.geometry import Array
from sdc.simulator.lidar import Lidar
from sdc.simulator.physics import CarState
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track

OBS_LIMIT = 5.0  # observations are clipped to this
ACCEL_SCALE = 10.0  # m/s², about 1 g


def frame_size(s: EnvSettings) -> int:
    own = 6 + 2 * s.told_road if s.observation == "sim" else 7
    return s.lidar.beams + own + s.feel_wheelspin


def delayed(line: deque[np.ndarray], delays: np.ndarray) -> np.ndarray:
    """Each car's row from `delays` steps back; the newest entry is last."""
    if len(line) == 1 or (delays == len(line) - 1).all():
        return line[0]
    return np.stack(line)[len(line) - 1 - delays, np.arange(len(delays))]


class Senses:
    def __init__(self, car: Car, settings: EnvSettings) -> None:
        self.s = settings
        self.params = p = car.params()
        self.lidar = Lidar(settings.lidar, mount=(float(np.max(car.footprint[:, 0])), 0.0))
        self.scan_every = max(1, round(settings.agent_hz / settings.lidar.scan_hz))
        turn = math.atan(p.lr / p.wheelbase * math.tan(p.max_steer))
        self.max_yaw_rate = p.max_speed * math.sin(turn) / p.lr
        self.clear()

    def clear(self) -> None:
        s, n = self.s, self.s.cars
        self.scan = np.zeros((n, s.lidar.beams))
        self.accel: Array = np.zeros((n, 2))  # forward and sideways, m/s², as an IMU feels it
        self._last_v: Array = np.zeros((n, 2))
        empty = np.zeros((n, frame_size(s)), dtype=np.float32)
        size = s.observation_delay + s.randomise.extra_observation_delay + 1
        self.frames: deque[np.ndarray] = deque([empty.copy() for _ in range(size)], size)
        size = s.history * s.history_stride
        self.past: deque[np.ndarray] = deque([empty.copy() for _ in range(size)], size)

    def feel(self, state: CarState, dt: float) -> None:
        """Update the acceleration: the change of the car's velocity plus its turning."""
        self.accel[:, 0] = (state.vx - self._last_v[:, 0]) / dt - state.vy * state.yaw_rate
        self.accel[:, 1] = (state.vy - self._last_v[:, 1]) / dt + state.vx * state.yaw_rate
        self._last_v[:] = np.column_stack([state.vx, state.vy])

    def look(
        self,
        track: Track,
        state: CarState,
        discs: Array,
        condition: CarCondition,
        rng: np.random.Generator,
        scanning: np.ndarray,
        steps: np.ndarray,
        last_controls: Array,
        place: tuple[np.ndarray, Array, Array],
    ) -> np.ndarray:
        """One new frame per car. Only the `scanning` cars get a new LiDAR scan. `place` is
        where each car is on the track: segment, metres off the centre line, direction."""
        s, p = self.s, self.params
        if scanning.any():
            self.scan[scanning] = self.lidar.scan(
                track, state.subset(scanning), rng, condition.lidar_noise[scanning], discs
            )
        real = s.observation == "hardware"
        # a real car only has its wheel encoder, which stops when the wheels lock
        speed = (state.wheel if real else state.vx) / p.max_speed
        turning = state.yaw_rate / self.max_yaw_rate
        motion = np.column_stack([speed, state.vy / p.max_speed, turning, self.accel / ACCEL_SCALE])
        motion[:, 2:] += condition.imu_bias
        if s.motion_noise > 0:
            motion = motion + s.motion_noise * rng.standard_normal(motion.shape)
        # a simulated car knows its sideways speed, a real one feels the acceleration instead
        motion = motion[:, [0, 2, 3, 4]] if real else motion[:, :3]
        parts = [
            self.scan / s.lidar.max_range,
            motion,
            (state.steer / p.max_steer)[:, None],
            last_controls[:, 1:3],
        ]
        if not real and s.told_road:
            parts.append(self._on_the_road(track, state, *place))
        if s.feel_wheelspin:
            parts.append(((state.wheel - state.vx) / p.max_speed)[:, None])
        frame = np.clip(np.hstack(parts), -OBS_LIMIT, OBS_LIMIT).astype(np.float32)
        if s.disturbances.active:
            frame[condition.dead_sensors(steps)] = 0.0
        return frame

    @staticmethod
    def _on_the_road(
        track: Track, state: CarState, segment: np.ndarray, lateral: Array, direction: Array
    ) -> Array:
        """How far each car points away from the road, and how far off its centre it is."""
        ahead = track.headings[segment] + np.where(direction < 0, math.pi, 0)
        off_angle = np.mod(state.yaw - ahead + math.pi, 2 * math.pi) - math.pi
        half_width = track.width[segment] / 2
        return np.column_stack([off_angle / math.pi, lateral * direction / half_width])

    def start_over(self, mask: np.ndarray) -> None:
        """The masked cars are standing still."""
        self.accel[mask] = self._last_v[mask] = 0.0

    def current(self, condition: CarCondition) -> np.ndarray:
        """The frame each driver gets now, late if its sensors are."""
        return delayed(self.frames, condition.observation_delays).copy()

    def with_history(self, frame: np.ndarray) -> np.ndarray:
        """`frame` followed by earlier ones, newest first, if the settings ask for them."""
        h, stride = self.s.history, self.s.history_stride
        if not h:
            return frame
        return np.hstack([frame, *(self.past[-k * stride] for k in range(1, h + 1))])
