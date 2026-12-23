"""What the viewer draws: a track and where the cars are. It comes from the viewer's own env
or from frames a training process sends, and the drawing code doesn't care which."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from sdc.simulator.env import BatchedEnv
from sdc.simulator.track import Track

# metres between two drawn steps beyond which a car is taken to have restarted
MAX_GLIDE = 5.0


@dataclass
class Scene:
    track: Track
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray
    scan: np.ndarray  # (cars, beams) metres
    laps: np.ndarray
    angles: np.ndarray = field(default_factory=lambda: np.zeros(0))  # beam angles, car frame
    mount: tuple[float, float] = (0.0, 0.0)  # LiDAR position on the car

    @property
    def n(self) -> int:
        return len(self.x)

    @classmethod
    def from_env(cls, env: BatchedEnv, laps: np.ndarray) -> Scene:
        st = env.state
        return cls(
            env.track,
            st.x.copy(),
            st.y.copy(),
            st.yaw.copy(),
            st.vx.copy(),
            env.senses.scan.copy(),
            laps,
            env.senses.lidar.angles,
            env.senses.lidar.mount,
        )

    def update(self, frame: dict[str, Any]) -> None:
        """Take car positions from a training frame."""
        for name in ("x", "y", "yaw", "vx", "scan", "laps"):
            setattr(self, name, np.asarray(frame[name]))

    def beams(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Start (2,) and ends (beams, 2) of car i's LiDAR rays, world coordinates."""
        c, s = np.cos(self.yaw[i]), np.sin(self.yaw[i])
        mx, my = self.mount
        origin = np.array([self.x[i] + c * mx - s * my, self.y[i] + s * mx + c * my])
        angles = self.yaw[i] + self.angles
        ends = origin + self.scan[i][:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        return origin, ends

    def since(self, before: Scene, t: float) -> Scene:
        """This scene drawn a fraction t of the way from `before`, so the cars glide at the
        screen's frame rate instead of jumping once per sim step. A car that moved further
        than a reset could explain has just restarted, and is shown where it is now."""
        if before.track is not self.track or before.n != self.n or t >= 1:
            return self
        t = max(t, 0.0)
        dx, dy = self.x - before.x, self.y - before.y
        turn = (self.yaw - before.yaw + np.pi) % (2 * np.pi) - np.pi
        keep = np.hypot(dx, dy) > MAX_GLIDE
        lerp = np.where(keep, 1.0, t)
        return replace(
            self,
            x=before.x + lerp * dx,
            y=before.y + lerp * dy,
            yaw=before.yaw + lerp * turn,
            vx=before.vx + lerp * (self.vx - before.vx),
            scan=before.scan + lerp[:, None] * (self.scan - before.scan),
        )
