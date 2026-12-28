"""The black marks and the smoke a sliding car leaves behind."""

from __future__ import annotations

import math
import time

import pyglet
from pyglet import shapes

from sdc.simulator.car import CarParams

MARKS = 500  # pieces of tyre mark kept; the oldest go first
PUFFS = 48
STEP = 0.06  # metres of slide per piece
SMOKE_SECONDS = 0.9
SMOKE_FROM = 0.35  # how hard a slide has to be to smoke, 0..1


class TyreMarks:
    """Drawn in metres, between the road and the cars."""

    def __init__(self) -> None:
        self.batch = pyglet.graphics.Batch()
        marks = pyglet.graphics.Group(order=0)
        smoke = pyglet.graphics.Group(order=1)
        self.marks = [
            shapes.Line(0, 0, 0, 0, thickness=0.055, color=(18, 18, 20, 0), batch=self.batch,
                        group=marks)
            for _ in range(MARKS)
        ]  # fmt: skip
        self.puffs = [
            shapes.Circle(0, 0, 0.1, segments=20, color=(225, 225, 230, 0), batch=self.batch,
                          group=smoke)
            for _ in range(PUFFS)
        ]  # fmt: skip
        self.born = [-math.inf] * PUFFS
        self.next_mark = self.next_puff = 0
        self.last: list[tuple[float, float]] | None = None  # where the rear wheels were

    def clear(self) -> None:
        for shape in (*self.marks, *self.puffs):
            shape.opacity = 0
        self.born = [-math.inf] * PUFFS
        self.last = None

    def follow(self, x: float, y: float, yaw: float, slide: float, p: CarParams) -> None:
        """The watched car is here now, sliding this hard (0 to 1)."""
        c, s = math.cos(yaw), math.sin(yaw)
        wheels = [
            (x - c * p.lr - s * side, y - s * p.lr + c * side)
            for side in (-0.4 * p.width, 0.4 * p.width)
        ]
        last, self.last = self.last, wheels
        if last is None:
            return
        moved = math.dist(last[0], wheels[0])
        if moved < STEP:
            self.last = last
            return
        if slide <= 0 or moved > 1:  # it grips, or it started again somewhere else
            return
        for a, b in zip(last, wheels, strict=True):
            mark = self.marks[self.next_mark]
            mark.x, mark.y, mark.x2, mark.y2 = *a, *b
            mark.opacity = round(40 + 110 * slide)
            self.next_mark = (self.next_mark + 1) % MARKS
        if slide > SMOKE_FROM:
            self.puffs[self.next_puff].position = wheels[self.next_puff % 2]
            self.born[self.next_puff] = time.monotonic()
            self.next_puff = (self.next_puff + 1) % PUFFS

    def draw(self) -> None:
        now = time.monotonic()
        for puff, born in zip(self.puffs, self.born, strict=True):
            age = (now - born) / SMOKE_SECONDS
            if age < 1:
                puff.radius = 0.08 + 0.3 * age
                puff.opacity = round(80 * (1 - age))
            elif puff.opacity:
                puff.opacity = 0
        self.batch.draw()
