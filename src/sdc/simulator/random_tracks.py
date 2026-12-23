"""Random closed tracks for training, so the agent learns to drive instead of memorising one map.

Shape: scatter points, take their convex hull, then split every edge and push the midpoint in
or out a random amount, a few times over. Pushing in makes the dents, hairpins and chicanes
that a plain hull or circle never has. The outline is then blurred along its length to round
off sharp corners (a spline through the points would keep them sharp), and checked like a
drawn track.

Tracks made that way have no real corners, and drivers that only knew them crashed on drawn
ones. So a share of the tracks (`corners`) is made like a drawing instead: straights, joined by
corners from the sharpest the pen can draw to wide sweeps.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull

from sdc.settings import Settings, SettingsError
from sdc.simulator import geometry as geo
from sdc.simulator.geometry import Array
from sdc.simulator.track import Track, TrackSpec, find_problems

SHARPEST = 1.15  # tightest corner, in half widths; the drawing pen gets about this sharp


@dataclass(frozen=True)
class TrackGenSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    size: float = 14.0  # points are scattered in a square of this half-width, metres
    points: tuple[int, int] = (10, 20)
    detail_passes: int = 2  # rounds of splitting edges
    complexity: float = 0.45  # how far midpoints move, as a fraction of the edge length
    smoothing: float = 3.0  # blur along the outline, metres; bigger = rounder corners
    min_radius: float = 2.0  # tightest bend allowed; the built-in car can turn in about 1.25 m
    width: tuple[float, float] = (1.4, 2.4)
    width_waves: int = 3  # how many times the width narrows and widens per lap
    spacing: float = 0.25
    resolution: float = 0.05
    max_attempts: int = 200
    # the share of tracks made of straights and corners, how many points they start from, and
    # the radius of their widest corner
    corners: float = 0.0
    corner_points: tuple[int, int] = (4, 12)
    corner_radius: float = 5.0

    def validate(self) -> None:
        lo, hi = self.points
        if not 4 <= lo <= hi:
            raise SettingsError("points must be (min, max) with min >= 4")
        if not 0 <= self.complexity < 1:
            raise SettingsError("complexity must be in [0, 1)")
        if not 0 < self.width[0] <= self.width[1]:
            raise SettingsError("width must be (min, max) with 0 < min <= max")
        if self.min_radius < 0:
            raise SettingsError("min_radius can't be negative")
        if not 0 <= self.corners <= 1:
            raise SettingsError("corners must be in [0, 1]")
        if not 4 <= self.corner_points[0] <= self.corner_points[1]:
            raise SettingsError("corner_points must be (min, max) with min >= 4")


def generate(
    rng: np.random.Generator, settings: TrackGenSettings | None = None, track_id: str = "generated"
) -> TrackSpec:
    """A random valid closed track. Raises RuntimeError if none is found within max_attempts."""
    cfg = settings or TrackGenSettings()
    if cfg.corners > 0 and rng.random() < cfg.corners:
        return _with_corners(rng, cfg, track_id)
    for _ in range(cfg.max_attempts):
        line = _smooth(_control_polygon(rng, cfg), cfg)
        if np.abs(geo.curvature(line, closed=True)).max() * cfg.min_radius > 1:
            continue

        frac = geo.cumulative_length(line, closed=True)[:-1] / geo.total_length(line, True)
        lo, hi = cfg.width
        wave = np.sin(2 * np.pi * cfg.width_waves * frac + rng.uniform(0, 2 * np.pi))
        widths = (lo + hi) / 2 + (hi - lo) / 2 * wave

        if find_problems(line, widths, closed=True):
            continue
        return TrackSpec(
            id=track_id,
            centerline=[(float(x), float(y)) for x, y in line],
            width=[float(w) for w in widths],
            closed=True,
            resolution=cfg.resolution,
        )
    raise RuntimeError(f"no valid track after {cfg.max_attempts} attempts; loosen the settings")


def _with_corners(rng: np.random.Generator, cfg: TrackGenSettings, track_id: str) -> TrackSpec:
    """A track of straights and corners, each corner with a radius of its own."""
    width = float(rng.uniform(*cfg.width))
    # simple shapes are the easiest to get right, so without asking for a number of turns nearly
    # every track would be a plain box. 1 is a loop that only turns one way
    turns = rng.uniform(1.0, 2.5)
    for attempt in range(cfg.max_attempts):
        poly = _spiky_polygon(rng, cfg)
        if _turns(poly) < turns * (1 - attempt / cfg.max_attempts):
            continue
        line = _round_corners(poly, rng, SHARPEST * width / 2, cfg.corner_radius)
        if line is None:
            continue
        line = geo.resample(line, cfg.spacing, closed=True)
        widths = np.full(len(line), width)
        if find_problems(line, widths, closed=True):
            continue
        points = [(float(x), float(y)) for x, y in line]
        return TrackSpec(track_id, points, widths.tolist(), closed=True, resolution=cfg.resolution)
    raise RuntimeError(f"no valid track after {cfg.max_attempts} attempts; loosen the settings")


def _turns(poly: Array) -> float:
    """How many full turns a car makes going round, left and right both counted."""
    edge = np.roll(poly, -1, axis=0) - poly
    heading = np.arctan2(edge[:, 1], edge[:, 0])
    return float(np.abs(geo.wrap_angle(np.roll(heading, -1) - heading)).sum() / (2 * np.pi))


def _spiky_polygon(rng: np.random.Generator, cfg: TrackGenSettings) -> Array:
    """Points round a centre, some near it and some far: boxes, triangles, stars and hairpins."""
    n = int(rng.integers(cfg.corner_points[0], cfg.corner_points[1] + 1))
    angle = 2 * np.pi * (np.arange(n) + rng.uniform(-0.4, 0.4, n)) / n
    far = cfg.size * rng.uniform(rng.uniform(0.2, 0.9), 1.0, n) * 1.2
    return np.column_stack([far * np.cos(angle), far * np.sin(angle)])


def _round_corners(
    poly: Array, rng: np.random.Generator, tightest: float, widest: float
) -> Array | None:
    """The polygon with every corner replaced by an arc. None if one doesn't fit."""
    into = poly - np.roll(poly, 1, axis=0)
    length = np.linalg.norm(into, axis=1)
    into /= length[:, None]
    out = np.roll(into, -1, axis=0)
    turn = np.arctan2(geo.cross2(into, out), (into * out).sum(axis=1))
    # an arc of radius r starts r x tan(turn / 2) before the corner: at most half the edge
    room = 0.48 * np.minimum(length, np.roll(length, -1)) / np.tan(np.abs(turn) / 2)
    if (room < tightest).any():
        return None
    wanted = np.exp(rng.uniform(np.log(tightest), np.log(max(widest, tightest)), len(poly)))
    pieces = []
    for corner, a, angle, r in zip(poly, into, turn, np.minimum(wanted, room), strict=True):
        start = corner - a * r * np.tan(abs(angle) / 2)
        side = np.sign(angle) * np.array([-a[1], a[0]])  # towards the arc's centre
        t = np.linspace(0, abs(angle), 2 + int(abs(angle) * r / 0.05))[:, None]
        pieces.append(start + r * (np.sin(t) * a + (1 - np.cos(t)) * side))
    return np.vstack(pieces)


def _control_polygon(rng: np.random.Generator, cfg: TrackGenSettings) -> Array:
    n = int(rng.integers(cfg.points[0], cfg.points[1] + 1))
    scatter = rng.uniform(-cfg.size, cfg.size, size=(n, 2))
    poly = scatter[ConvexHull(scatter).vertices]  # counter-clockwise

    for _ in range(cfg.detail_passes):
        nxt = np.roll(poly, -1, axis=0)
        edge = nxt - poly
        length = np.linalg.norm(edge, axis=1, keepdims=True)
        inward = np.column_stack([-edge[:, 1], edge[:, 0]]) / length  # left of a ccw loop
        push = rng.uniform(-1, 1, size=(len(poly), 1)) * cfg.complexity * length
        mids = (poly + nxt) / 2 + inward * push
        poly = np.column_stack([poly, mids]).reshape(-1, 2)
    return poly


def _smooth(poly: Array, cfg: TrackGenSettings) -> Array:
    line = geo.resample(poly, cfg.spacing, closed=True)
    sigma = cfg.smoothing / cfg.spacing
    line = gaussian_filter1d(line, sigma, axis=0, mode="wrap")
    # blurring shrinks the loop a little and bunches points up; space them out again
    return geo.resample(line, cfg.spacing, closed=True)


class TrackPool:
    """Tracks built once and reused, so training never rebuilds a map per episode."""

    def __init__(
        self,
        size: int,
        seed: int,
        settings: TrackGenSettings | None = None,
        extra: Iterable[Track] = (),
    ) -> None:
        rng = np.random.default_rng(seed)
        self.tracks = [
            Track(generate(rng, settings, f"gen-{seed}-{i}")) for i in range(size)
        ] + list(extra)
        if not self.tracks:
            raise ValueError("track pool is empty")

    def __len__(self) -> int:
        return len(self.tracks)

    def sample(self, rng: np.random.Generator) -> Track:
        return self.tracks[int(rng.integers(len(self.tracks)))]
