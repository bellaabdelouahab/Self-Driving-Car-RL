"""What is painted on and beside the road, as shapes instead of pixels: edge lines, kerbs, the
centre dashes and the start line. They stay sharp however close the camera gets, where the
picture of the track (themes.py) turns blurry."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from sdc.app.themes import DASH, KERB_BLOCK, KERB_WIDTH, LINE, Theme, kerb_runs, noise_tile
from sdc.simulator import geometry as geo
from sdc.simulator.geometry import Array
from sdc.simulator.track import Track

STEP = KERB_BLOCK / 4  # metres of road per piece
SLAB, KERBSTONE = 0.5, 0.05  # metres, of the pavement beside a street
CHECK = 0.1  # metres, a square of the start line
GRID_PLACES, GRID_GAP = 8, 0.55  # how many places to start from, and metres between two
GRID_WIDE, GRID_LINE = 0.36, 0.025  # metres, of a place and of its painted line
GRAIN_PIXELS, GRAIN_METRES = 512, 3.2  # the fine texture laid over everything, and its size


class Lines:
    """Four-cornered pieces, each corner with its colour."""

    def __init__(self, track: Track, theme: Theme) -> None:
        self.corners: list[Array] = []  # (n, 4, 2) metres
        self.colors: list[np.ndarray] = []  # (n, 4, 3)
        self.track = track
        line, s, width, tight = kerb_runs(track)
        self.length = track.length
        self.s = np.append(np.arange(0, self.length, STEP), self.length)
        if track.closed:  # so that the last piece meets the first
            line, width = np.vstack([line, line[:1]]), np.append(width, width[0])
            s = np.append(s, self.length)
            tight = np.append(tight, tight[0])
        self.line = np.column_stack([np.interp(self.s, s, line[:, k]) for k in (0, 1)])
        ring = self.line[:-1] if track.closed else self.line
        way = geo.tangents(ring, track.closed)
        if track.closed:
            way = np.vstack([way, way[:1]])
        self.left = np.column_stack([-way[:, 1], way[:, 0]])
        self.half = np.interp(self.s, s, width) / 2
        self.kerbed = np.interp(self.s, s, tight.astype(float)) > 0.5
        self._draw(theme)

    def _draw(self, t: Theme) -> None:
        for side in (1, -1):
            if t.kerbs is not None:
                red, white = (np.asarray(c, float) for c in t.kerbs)
                block = np.floor((self.s[:-1] + STEP / 2) / KERB_BLOCK) % 2 == 0
                color = np.where(block[:, None], red, white)
                there = self.kerbed[:-1] & self.kerbed[1:]
                self._strip(side, -KERB_WIDTH, 0.0, color, there, outer=0.82)
            if t.slabs and t.band is not None:  # paving stones, the kerbstone lighter
                gap = (self.s[:-1] / SLAB) % 1 < STEP / SLAB
                stone = np.asarray(t.band, float) * np.where(gap, 0.85, 1.0)[:, None]
                self._strip(side, -t.band_width, -KERBSTONE, stone)
                self._strip(side, -KERBSTONE, 0.0, stone + 30)
            if t.edge_line is not None:
                self._strip(side, 0.0, LINE[0], np.asarray(t.road, float))  # a clean road edge
                paint = t.edge_line_right if side < 0 and t.edge_line_right else t.edge_line
                self._strip(side, *LINE, np.asarray(paint, float))
        if t.centre_dash is not None:
            on = ((self.s[:-1] + STEP / 2) / DASH[0]) % 1 < 0.5
            if t.zebra:  # not across the crossing
                here = float(self.track._s[self.track.spec.start_index])
                on &= (self.s[:-1] - here) % self.length > 1.1
            a, b = (self.line + self.left * e for e in (-DASH[1], DASH[1]))
            self._pieces(
                a, b, np.asarray(t.centre_dash, float), np.asarray(t.centre_dash, float), on
            )
        if t.checker:
            self._start_line()
        if t.grid:
            self._grid()
        if t.zebra:
            self._zebra()

    def _strip(
        self,
        side: int,
        near: float,
        far: float,
        color: Array,
        where: np.ndarray | None = None,
        outer: float = 1.0,
    ) -> None:
        """A band along the road, from `near` to `far` metres inside its edge. `outer` darkens
        the `near` side."""
        a, b = (self.line + self.left * (side * (self.half - e))[:, None] for e in (near, far))
        self._pieces(a, b, color * outer, color, where)

    def _pieces(
        self, a: Array, b: Array, color_a: Array, color_b: Array, where: np.ndarray | None
    ) -> None:
        corners = np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1)
        n = len(corners)
        ca, cb = np.broadcast_to(color_a, (n, 3)), np.broadcast_to(color_b, (n, 3))
        colors = np.stack([ca, ca, cb, cb], axis=1)
        if where is not None:
            corners, colors = corners[where], colors[where]
        self.corners.append(corners)
        self.colors.append(colors)

    def _box(self, x: float, y: float, w: float, h: float, shade: float = 236.0) -> None:
        """A painted box. Its corner is `x` metres ahead of the start and `y` to its left."""
        start = self.track.pose_at(float(self.track._s[self.track.spec.start_index]))
        ahead = np.array([np.cos(start.yaw), np.sin(start.yaw)])
        left = np.array([-ahead[1], ahead[0]])
        corner = np.array([start.x, start.y]) + ahead * x + left * y
        corners = [corner, corner + ahead * w, corner + ahead * w + left * h, corner + left * h]
        self.corners.append(np.array([corners]))
        self.colors.append(np.full((1, 4, 3), shade))

    def _half_at_start(self) -> float:
        return float(self.track.width[self.track.spec.start_index]) / 2 - LINE[1]

    def _start_line(self) -> None:
        half = self._half_at_start()
        edges = np.clip(
            np.arange(-np.ceil(half / CHECK), np.ceil(half / CHECK) + 1) * CHECK, -half, half
        )
        for row in (-1, 0):
            for k, (lo, hi) in enumerate(pairwise(edges)):
                self._box(row * CHECK, lo, CHECK, hi - lo, 20.0 if (row + k) % 2 else 240.0)

    def _grid(self) -> None:
        """Places to start from, right and left in turn, as far as the road is straight."""
        middle = 0.48 * self._half_at_start()
        here = float(self.track._s[self.track.spec.start_index])
        yaw = self.track.pose_at(here).yaw
        for k in range(GRID_PLACES):
            back = 0.35 + k * GRID_GAP
            if back > here and not self.track.closed:
                return
            if abs(np.sin(self.track.pose_at((here - back) % self.length).yaw - yaw)) > 0.12:
                return
            y = (middle if k % 2 else -middle) - GRID_WIDE / 2
            self._box(-back, y, GRID_LINE, GRID_WIDE)
            for edge in (y, y + GRID_WIDE - GRID_LINE):
                self._box(-back - 0.16, edge, 0.16, GRID_LINE)

    def _zebra(self) -> None:
        half = self._half_at_start() - 0.05
        bars = max(3, round(2 * half / 0.26))
        wide = 2 * half / (2 * bars - 1)
        for k in range(bars):
            self._box(0.35, -half + 2 * k * wide, 0.6, wide)
        self._box(0.12, -half, 0.06, half)  # where the traffic waits

    def triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points (n, 2), their colours (n, 4) as bytes, and three point numbers per triangle."""
        if not self.corners:
            return np.zeros((0, 2)), np.zeros((0, 4), np.uint8), np.zeros((0, 3), int)
        points = np.concatenate(self.corners).reshape(-1, 2)
        rgb = np.concatenate(self.colors).reshape(-1, 3)
        rgba = np.column_stack([rgb, np.full(len(rgb), 255)]).clip(0, 255).astype(np.uint8)
        first = np.arange(0, len(points), 4)[:, None]
        return points, rgba, np.vstack([first + np.array(half) for half in ((0, 1, 2), (0, 2, 3))])


def grain_picture() -> np.ndarray:
    """Light and dark specks to lay over the picture of the track, so that asphalt and grass
    have some texture up close. It repeats without a seam."""
    fine = noise_tile(GRAIN_PIXELS, 1.1, 21)
    coarse = noise_tile(GRAIN_PIXELS, 3.0, 22)
    n = 0.65 * fine + 0.35 * coarse
    rgba = np.zeros((GRAIN_PIXELS, GRAIN_PIXELS, 4), np.uint8)
    rgba[..., :3] = np.where(n > 0, 255, 0)[..., None]
    rgba[..., 3] = np.abs(n) * np.where(n > 0, 38, 66)
    return rgba
