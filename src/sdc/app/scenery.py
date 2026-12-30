"""What stands around the road, seen from above: trees, rocks and rooftops. Only a picture: the
cars can't reach any of it, and the drivers don't see it."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from sdc.simulator import geometry as geo
from sdc.simulator.geometry import Array
from sdc.simulator.track import Track

CELL = 0.25  # metres, of the map that says how far the road is
SHADOW = np.array([0.55, -0.45])  # where a shadow falls, per metre of height
BLOCK, ALLEY = 6.0, 0.7  # metres: a city block, and the gap between buildings
FAR = 14.0  # metres from the road where nothing stands any more
VARIANTS = 12  # different trees of a kind
SMALLEST = 1.3  # metres, of a building's side

Colour = tuple[int, int, int]
PINES = ((44, 74, 48), (52, 84, 50), (38, 66, 46))
LEAVES = ((74, 116, 50), (88, 128, 56), (62, 102, 48))
AUTUMN = ((150, 104, 46), (128, 116, 52), (92, 108, 50))
ROOFS = ((142, 92, 74), (164, 158, 148), (120, 124, 130), (176, 150, 118), (98, 104, 112))
DARK_ROOFS = ((24, 25, 44), (30, 28, 52), (20, 24, 40))
NEON = ((255, 70, 170), (90, 140, 255), (160, 90, 255), (60, 220, 210))


class Paper:
    """A picture to paint on, in metres from its bottom-left corner."""

    def __init__(self, img: np.ndarray, pixel: float) -> None:
        self.img, self.pixel = img, pixel
        self.through: np.ndarray | None = None  # how much of what lies under it still shows

    def _part(self, x: float, y: float, rows: int, cols: int) -> tuple[Any, Any] | None:
        """Where a small picture with its middle at (x, y) goes, and which part of it fits."""
        r0, c0 = round(y / self.pixel - rows / 2), round(x / self.pixel - cols / 2)
        a, b = max(r0, 0), max(c0, 0)
        c, d = min(r0 + rows, self.img.shape[0]), min(c0 + cols, self.img.shape[1])
        if a >= c or b >= d:
            return None
        return (slice(a, c), slice(b, d)), (slice(a - r0, c - r0), slice(b - c0, d - c0))

    def paint(self, x: float, y: float, colour: np.ndarray, cover: np.ndarray) -> None:
        """Lay a small picture on the big one, with its middle at (x, y)."""
        found = self._part(x, y, *cover.shape)
        if found is None:
            return
        here, part = found
        view = self.img[here]
        colour = colour[part] if colour.ndim == 3 else colour
        view += (colour - view) * cover[part][..., None]
        if self.through is not None:
            self.through[here] *= 1 - cover[part]

    def stamp(self, x: float, y: float, other: Paper) -> None:
        """Lay another paper on this one."""
        assert other.through is not None
        found = self._part(x, y, *other.through.shape)
        if found is not None:
            here, part = found
            self.img[here] = self.img[here] * other.through[part][..., None] + other.img[part]

    def box(
        self, x: float, y: float, w: float, h: float, colour: object, cover: float = 1.0
    ) -> None:
        """A rectangle with its bottom-left corner at (x, y)."""
        cols, rows = (max(1, round(v / self.pixel)) for v in (w, h))
        full = np.full((rows, cols), cover, np.float32)
        self.paint(x + w / 2, y + h / 2, np.asarray(colour, np.float32), full)


class Canvas(Paper):
    """The picture of a track, which knows how far the road is from anywhere in it."""

    def __init__(self, img: np.ndarray, low: Array, pixel: float, track: Track) -> None:
        super().__init__(img, pixel)
        self.size = np.array([img.shape[1], img.shape[0]]) * pixel
        line = geo.resample(track.centerline, 0.25, track.closed)
        s = geo.cumulative_length(line, track.closed)[: len(line)]
        half = np.interp(s, track._s[: len(track.width)], track.width) / 2
        cols, rows = (np.ceil(self.size / CELL)).astype(int)
        x, y = np.meshgrid((np.arange(cols) + 0.5) * CELL, (np.arange(rows) + 0.5) * CELL)
        away, nearest = cKDTree(line - low).query(np.column_stack([x.ravel(), y.ravel()]))
        self.to_road = (away - half[nearest]).reshape(rows, cols)  # metres

    def room(self, x: float, y: float) -> float:
        """Metres from here to the road, or to the edge of the picture if that is closer."""
        rows, cols = self.to_road.shape
        row, col = min(int(y / CELL), rows - 1), min(int(x / CELL), cols - 1)
        edge = min(x, y, self.size[0] - x, self.size[1] - y)
        return min(float(self.to_road[row, col]), edge)

    def room_around(self, x: float, y: float, w: float, h: float) -> float:
        """The same for a whole rectangle."""
        if x < 0 or y < 0 or x + w > self.size[0] or y + h > self.size[1]:
            return -1.0
        rows = slice(int(y / CELL), int((y + h) / CELL) + 1)
        cols = slice(int(x / CELL), int((x + w) / CELL) + 1)
        return float(self.to_road[rows, cols].min())


def disc(radius: float, pixel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a small round picture: x and y from -1 to 1, and the angle."""
    n = max(3, 2 * math.ceil(1.15 * radius / pixel) + 1)
    v = (np.arange(n) - n // 2) * pixel / radius
    x, y = np.meshgrid(v, v)
    return x.astype(np.float32), y.astype(np.float32), np.arctan2(y, x)


def shadow(c: Paper, x: float, y: float, radius: float, height: float) -> None:
    u, v, _ = disc(radius * 1.1, c.pixel)
    cover = 0.38 * np.clip((1 - np.hypot(u, v)) * 4, 0, 1)
    x, y = np.array([x, y]) + SHADOW * height
    c.paint(x, y, np.array([12, 16, 20], np.float32), cover)


def leafy_tree(
    c: Paper, x: float, y: float, r: float, colour: Colour, rng: np.random.Generator
) -> None:
    """A round crown made of smaller ones, lit from the top left."""
    shadow(c, x, y, r, r * 0.7)
    for k in range(9):
        size = r * (0.62 if k == 0 else rng.uniform(0.34, 0.5))
        turn, out = 2.4 * k + rng.uniform(0, 1), 0.0 if k == 0 else r - size
        dx, dy = out * math.cos(turn), out * math.sin(turn)
        u, v, _ = disc(size, c.pixel)
        far = np.hypot(u, v)
        light = 0.92 + 0.26 * (v - u) - 0.16 * far + 0.12 * (dy - dx) / r
        c.paint(
            x + dx,
            y + dy,
            np.asarray(colour, np.float32) * light[..., None],
            np.clip((1 - far) * size / c.pixel / 2, 0, 1),
        )


def pine(c: Paper, x: float, y: float, r: float, colour: Colour, rng: np.random.Generator) -> None:
    """Branches in rings, each ring lighter towards the top of the tree."""
    shadow(c, x, y, r * 0.85, r * 1.1)
    u, v, angle = disc(r, c.pixel)
    for ring, size in enumerate((1.0, 0.74, 0.5, 0.26)):
        points = 11 - 2 * ring
        reach = size * (0.86 + 0.14 * np.cos(points * angle + rng.uniform(0, 6)))
        light = 0.72 + 0.17 * ring + 0.2 * (v - u)
        cover = np.clip((reach - np.hypot(u, v)) * r / c.pixel / 1.5, 0, 1)
        c.paint(x, y, np.asarray(colour, np.float32) * light[..., None], cover)


def rock(c: Paper, x: float, y: float, r: float, colour: Colour, rng: np.random.Generator) -> None:
    shadow(c, x, y, r, r * 0.4)
    u, v, angle = disc(r, c.pixel)
    reach = 0.85 + 0.1 * np.cos(3 * angle + rng.uniform(0, 6)) + 0.05 * np.cos(5 * angle)
    light = np.where(v - u + rng.uniform(-0.3, 0.3) > 0, 1.12, 0.82)
    cover = np.clip((reach - np.hypot(u, v)) * r / c.pixel, 0, 1)
    c.paint(x, y, np.asarray(colour, np.float32) * light[..., None], cover)


Thing = Callable[[Paper, float, float, float, Colour, np.random.Generator], None]


def scatter(
    c: Canvas,
    rng: np.random.Generator,
    draw: Thing,
    colours: tuple[Colour, ...],
    every: float,
    sizes: tuple[float, float],
    keep_off: float,
    groups: float,
) -> None:
    """Things about `every` metres apart and `keep_off` metres from the road. `groups`, 0 to 1:
    how much of the land stays empty, so that they stand in groups."""
    stamps = []  # drawing one takes a while, so a few are drawn and used again and again
    for k in range(VARIANTS):
        r = sizes[0] + (sizes[1] - sizes[0]) * k / (VARIANTS - 1)
        n = 2 * math.ceil(2.2 * r / c.pixel) + 1  # room for its shadow
        paper = Paper(np.zeros((n, n, 3), np.float32), c.pixel)
        paper.through = np.ones((n, n), np.float32)
        middle = n * c.pixel / 2
        draw(paper, middle, middle, r, colours[k % len(colours)], rng)
        stamps.append((r, paper))
    a, b = rng.uniform(0, 6, 2)
    for gy in np.arange(c.size[1], 0, -every):  # from the back, so shadows fall on the next
        for gx in np.arange(0, c.size[0], every):
            x, y = gx + rng.uniform(0, every), gy - rng.uniform(0, every)
            r, paper = stamps[rng.integers(VARIANTS)]
            wooded = (math.sin(x / 3.1 + a) + math.sin(y / 2.7 + b) + 2) / 4
            if wooded > groups and r + keep_off < c.room(x, y) < FAR:
                c.stamp(x, y, paper)


def city(c: Canvas, rng: np.random.Generator, keep_off: float, neon: bool) -> None:
    """Rooftops, with a small park here and there. A block the road cuts through is split into
    smaller ones until they fit beside it."""

    def fill(x: float, y: float, w: float, h: float) -> None:
        room = c.room_around(x, y, w, h)
        if room > FAR:
            return
        if room > keep_off:
            if not neon and rng.random() < 0.2:
                park(x, y, w, h)
            elif min(w, h) > 4 and rng.random() < 0.6:
                split(x, y, w, h)
            else:
                building(x, y, w, h)
        elif min(w, h) > 2 * SMALLEST + ALLEY:
            split(x, y, w, h)

    def split(x: float, y: float, w: float, h: float) -> None:
        left = (w - ALLEY) * rng.uniform(0.4, 0.6)
        low = (h - ALLEY) * rng.uniform(0.4, 0.6)
        for px, pw in ((x, left), (x + left + ALLEY, w - ALLEY - left)):
            for py, ph in ((y + low + ALLEY, h - ALLEY - low), (y, low)):
                fill(px, py, pw, ph)

    def park(x: float, y: float, w: float, h: float) -> None:
        c.box(x, y, w, h, (168, 164, 154))
        c.box(x + 0.12, y + 0.12, w - 0.24, h - 0.24, (94, 128, 66))
        for _ in range(max(1, round(w * h / 3))):
            r = min(rng.uniform(0.4, 0.8), min(w, h) / 2 - 0.15)
            place = [rng.uniform(r + 0.1, max(r + 0.11, side - r - 0.1)) for side in (w, h)]
            leaf = LEAVES[rng.integers(len(LEAVES))]
            leafy_tree(c, x + place[0], y + place[1], r, leaf, rng)

    def building(x: float, y: float, w: float, h: float) -> None:
        tall = rng.uniform(0.5, 1.3)
        dx, dy = SHADOW * tall
        roofs = DARK_ROOFS if neon else ROOFS
        roof = np.array(roofs[rng.integers(len(roofs))]) * rng.uniform(0.92, 1.08)
        for part in (0.35, 0.7, 1.0):
            c.box(x + dx * part, y + dy * part, w, h, (10, 12, 18), 0.2)
        c.box(x, y, w, h, roof * 1.28)  # the wall around the roof
        if neon and rng.random() < 0.4:
            light = np.array(NEON[rng.integers(len(NEON))])
            for grow, cover in ((0.3, 0.05), (0.2, 0.07), (0.1, 0.1)):
                c.box(x - grow, y - grow, w + 2 * grow, h + 2 * grow, light, cover)
            c.box(x, y, w, h, light * 0.8)
        rim = 0.06 if neon else 0.1
        c.box(x + rim, y + rim, w - 2 * rim, h - 2 * rim, roof * 0.8)
        c.box(x + rim, y + rim, w - 2 * rim - 0.06, h - 2 * rim - 0.06, roof)
        for _ in range(rng.integers(1, 4)):  # machines and skylights
            a, b = rng.uniform(0.25, 0.55, 2)
            if w - a < 0.7 or h - b < 0.7:
                continue
            px, py = x + rng.uniform(0.3, w - a - 0.3), y + rng.uniform(0.3, h - b - 0.3)
            c.box(px + 0.08, py - 0.08, a, b, (10, 12, 18), 0.35)
            window = np.array([255, 214, 140]) * 0.75 if neon else np.array([150, 176, 190])
            c.box(px, py, a, b, window if rng.random() < 0.4 else roof * 1.2)

    for x in np.arange(0, c.size[0], BLOCK + 2 * ALLEY):
        for y in np.arange(c.size[1] - BLOCK, -BLOCK, -(BLOCK + 2 * ALLEY)):
            fill(x, y, BLOCK, BLOCK)


def draw_scenery(kind: str, c: Canvas, keep_off: float) -> None:
    """`kind` as in Theme.scenery; `keep_off`: metres beside the road that stay clear."""
    rng = np.random.default_rng(5)
    if kind == "park":
        scatter(c, rng, leafy_tree, LEAVES, 1.7, (0.5, 1.0), keep_off, 0.55)
    elif kind == "forest":
        scatter(c, rng, rock, ((128, 122, 110), (110, 106, 98)), 2.6, (0.12, 0.32), 0.3, 0.2)
        scatter(c, rng, leafy_tree, AUTUMN, 3.4, (0.45, 0.8), keep_off, 0.4)
        scatter(c, rng, pine, PINES, 1.25, (0.5, 0.95), keep_off, 0.3)
    elif kind in ("city", "neon city"):
        city(c, rng, keep_off, neon=kind == "neon city")
