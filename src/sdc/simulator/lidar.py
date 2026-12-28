"""2D LiDAR, sphere-traced on the track's signed distance field.

Each beam jumps forward by the distance to the nearest wall, which is always a safe step, so
it reaches a wall in a few dozen steps instead of marching cell by cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit

from sdc.settings import Settings, SettingsError
from sdc.simulator.distance_field import world_at
from sdc.simulator.geometry import Array
from sdc.simulator.physics import CarState
from sdc.simulator.track import Track

HIT_TOLERANCE = 0.005
MAX_STEPS = 96


@dataclass(frozen=True)
class LidarSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    beams: int = 32
    fov_deg: float = 270.0
    max_range: float = 10.0
    noise: float = 0.01  # standard deviation as a fraction of the distance
    dropout: float = 0.0  # chance a beam returns nothing (reads as max range)
    scan_hz: float = 10.0
    sweep: bool = False  # beams fire one after another over the scan, as a spinning LiDAR's do
    mount: tuple[float, float] | None = None  # car frame; None = front centre of the car
    # share of the beams packed into the front `front_deg`, the rest spread over the remaining
    # directions; needs fov_deg 360. None = all evenly spread
    front_share: float | None = None
    front_deg: float = 120.0
    # a beam reports the nearest obstacle anywhere between it and its neighbours, as the
    # nearest reading of a dense LiDAR would; off, thin things can slip between two beams
    wide: bool = False

    def validate(self) -> None:
        if self.beams < 1:
            raise SettingsError("need at least one beam")
        if not 0 < self.fov_deg <= 360:
            raise SettingsError("fov_deg must be in (0, 360]")
        if self.max_range <= 0 or self.scan_hz <= 0:
            raise SettingsError("max_range and scan_hz must be positive")
        if self.noise < 0 or not 0 <= self.dropout < 1:
            raise SettingsError("noise must be >= 0 and dropout in [0, 1)")
        if self.front_share is not None:
            if self.fov_deg != 360 or not 0 < self.front_deg < 360:
                raise SettingsError("front_share needs fov_deg 360 and front_deg in (0, 360)")
            if not 0 < round(self.front_share * self.beams) < self.beams:
                raise SettingsError("front_share must leave beams for the front and the rest")


def beam_angles(beams: int, fov_deg: float) -> np.ndarray:
    """Beam directions relative to the car's heading, right to left."""
    fov = math.radians(fov_deg)
    if beams == 1:
        return np.zeros(1)
    if fov_deg == 360:
        return np.arange(beams) * (2 * math.pi / beams) - math.pi
    return np.linspace(-fov / 2, fov / 2, beams)


def sectors(s: LidarSettings) -> tuple[np.ndarray, np.ndarray]:
    """Every beam's direction, and half the angle it covers."""
    if s.front_share is None:
        angles = beam_angles(s.beams, s.fov_deg)
        gap = math.radians(s.fov_deg) / (s.beams if s.fov_deg == 360 else max(s.beams - 1, 1))
        return angles, np.full(s.beams, gap / 2)
    front, wide = round(s.front_share * s.beams), math.radians(s.front_deg)
    rest = s.beams - front
    ahead = (np.arange(front) + 0.5) * wide / front - wide / 2
    step = (2 * math.pi - wide) / rest
    behind = wide / 2 + (np.arange(rest) + 0.5) * step
    behind = np.where(behind >= math.pi - 1e-9, behind - 2 * math.pi, behind)
    angles = np.concatenate([ahead, behind])
    half = np.concatenate([np.full(front, wide / front / 2), np.full(rest, step / 2)])
    order = np.argsort(angles)
    return angles[order], half[order]


@njit(cache=True)
def nearest_disc(
    d: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    angles: np.ndarray,
    half: np.ndarray,
    discs: np.ndarray,
) -> None:
    """Shorten the beams (cars, beams), in place, to the nearest disc in each one's sector."""
    for i in range(d.shape[0]):
        for b in range(d.shape[1]):
            for k in range(discs.shape[0]):
                dx, dy = discs[k, 0] - x[i, b], discs[k, 1] - y[i, b]
                away = max(math.hypot(dx, dy), 1e-6)
                off = math.atan2(dy, dx) - yaw[i, b] - angles[b]
                off = (off + math.pi) % (2 * math.pi) - math.pi
                if abs(off) <= half[b] + math.asin(min(discs[k, 2] / away, 1.0)):
                    d[i, b] = min(d[i, b], max(away - discs[k, 2], 0.0))


@njit(cache=True)
def trace(
    sdf: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    angles: np.ndarray,
    max_range: float,
    discs: np.ndarray,
) -> np.ndarray:
    """Distance along every beam to the first wall, shape (cars, beams); the origin and
    heading are per beam, shape (cars, beams)."""
    out = np.empty((x.shape[0], angles.shape[0]))
    for i in range(x.shape[0]):
        for b in range(angles.shape[0]):
            dx = math.cos(yaw[i, b] + angles[b])
            dy = math.sin(yaw[i, b] + angles[b])
            t = 0.0
            for _ in range(MAX_STEPS):
                d = world_at(sdf, ox, oy, res, discs, x[i, b] + dx * t, y[i, b] + dy * t)
                if d <= HIT_TOLERANCE:
                    break
                t += d
                if t >= max_range:
                    t = max_range
                    break
            out[i, b] = max(t, 0.0)
    return out


class Lidar:
    def __init__(self, settings: LidarSettings, mount: tuple[float, float]) -> None:
        self.settings = settings
        self.mount = settings.mount or mount
        self.angles, self.half = sectors(settings)

    def scan(
        self,
        track: Track,
        state: CarState,
        rng: np.random.Generator | None = None,
        noise: Array | None = None,
        discs: Array | None = None,
    ) -> Array:
        """Distances in metres, shape (cars, beams). Pass `rng` to add noise and dropout;
        `noise` (cars,) replaces the setting's noise per car; `discs` (k, 3) are obstacles."""
        beams = len(self.angles)
        # how long before the scan ends each beam fired; the first beam is the oldest
        age = np.zeros(beams)
        if self.settings.sweep:
            age = (beams - 1 - np.arange(beams)) / beams / self.settings.scan_hz
        c, s = np.cos(state.yaw)[:, None], np.sin(state.yaw)[:, None]
        # where the car was then, rewound along its current motion
        yaw = state.yaw[:, None] - state.yaw_rate[:, None] * age
        x = state.x[:, None] - (state.vx[:, None] * c - state.vy[:, None] * s) * age
        y = state.y[:, None] - (state.vx[:, None] * s + state.vy[:, None] * c) * age
        mx, my = self.mount
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = x + c * mx - s * my, y + s * mx + c * my
        ox, oy = track.origin
        r = self.settings.max_range
        found = np.zeros((0, 3)) if discs is None else np.asarray(discs, dtype=np.float64)
        walls_only = found[:0] if self.settings.wide else found
        d = trace(track.sdf, ox, oy, track.resolution, x, y, yaw, self.angles, r, walls_only)
        if self.settings.wide:
            nearest_disc(d, x, y, yaw, self.angles, self.half, found)
        if rng is not None:
            sigma = self.settings.noise if noise is None else np.asarray(noise)[:, None]
            if np.any(sigma > 0):
                d = d * (1 + sigma * rng.standard_normal(d.shape))
            if self.settings.dropout > 0:
                d = np.where(rng.random(d.shape) < self.settings.dropout, r, d)
            d = np.clip(d, 0.0, r)
        return d
