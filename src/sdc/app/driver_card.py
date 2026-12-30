"""A driver in the Driver panel: its name, what it's good at and, for the built-in ones, how
good, from driving them all on the same tracks."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sdc.app.widgets import (
    ACCENT,
    DIM,
    EDGE,
    FACE,
    FONT,
    HOVER,
    PAD,
    PRESS,
    RADIUS,
    SMALL,
    TEXT,
    Button,
    _fit,
)
from sdc.training.library import RunInfo

RATINGS = ("Speed", "Sharp corners", "Slippery road")
MOST = 5  # dots
OFF = (84, 90, 102, 255)
WIDTH, HEIGHT = 470, 54  # points
DOT, SPACE = 6, 9  # points: a dot, and from one to the next


@dataclass(frozen=True)
class About:
    line: str
    ratings: tuple[int, int, int] | None = None


# speed on smooth tracks, crashes on sharp ones, and crashes on both at 70% grip
BUILTIN = {
    "self-taught": About("Worked out grip and faults by itself. Fast, a bit bold", (5, 4, 4)),
    "racer": About("The fastest, on smooth tracks and good tyres", (5, 3, 1)),
    "quick": About("Fast and safe on any track. The best all round", (4, 5, 5)),
    "drifter": About("Slides through the corners. For the show", (3, 5, 2)),
    "all-rounder": About("Copes when the car is damaged or changed", (4, 2, 2)),
    "adaptive": About("Feels its grip and slows down when it drops", (4, 1, 3)),
    "steady": About("Slow and calm. Rarely crashes on smooth tracks", (2, 2, 3)),
}


def title(name: str) -> str:
    """A run's name the way a person would write it."""
    for kind, shown in (("trained", ""), ("drawn", "Drawn ")):  # named after when it was made
        with suppress(ValueError):
            return shown + f"{datetime.strptime(name, kind + '-%Y%m%d-%H%M%S'):%d %b, %H:%M}"
    words = name.replace("_", " ").strip()
    return words[:1].upper() + words[1:]


def about(run: RunInfo) -> About:
    if run.name in BUILTIN:
        return BUILTIN[run.name]
    day = time.strftime("%d %b %Y", time.localtime(run.folder.stat().st_mtime))
    if not run.best:
        return About(f"Yours, from {day}. Not tested yet")
    crashed = run.best["crash_rate"]
    how = f"crashed in {crashed:.0%} of its tests" if crashed else "never crashed in its tests"
    return About(f"Yours, from {day}: {how}")


class DriverCard(Button):
    def __init__(self, run: RunInfo, on_click: Callable[[], None]) -> None:
        super().__init__(title(run.name), on_click)
        self.about = about(run)

    def measure(self, ui: float) -> tuple[float, float]:
        return WIDTH * ui, HEIGHT * ui

    def make(self) -> None:
        self._rect(EDGE, radius=RADIUS * self.ui)
        self._rect(FACE, order=1, radius=RADIUS * self.ui)
        self._label(bold=True)
        self._label(DIM, size=SMALL)
        if self.about.ratings is None:
            return
        for _ in RATINGS:
            self._label(DIM, size=SMALL)
            for _ in range(MOST):
                self._circle(ACCENT, order=2)

    def refresh(self) -> None:
        if not self.built:
            return
        r, ui = self.rect, self.ui
        edge, face, name, line, *rest = self.shapes
        _fit(edge, r)
        edge.color = ACCENT if self.active else EDGE
        _fit(face, r, (2 if self.active else 1) * ui)
        face.color = PRESS if self.pressed else HOVER if self.hovered else FACE
        name.text, name.font_size = self.text, FONT * ui
        name.color = ACCENT if self.active else TEXT
        name.position = (r.x + 1.5 * PAD * ui, r.y + r.h * 0.68, 0)
        line.text, line.font_size = self.about.line, SMALL * ui
        line.position = (r.x + 1.5 * PAD * ui, r.y + r.h * 0.3, 0)
        if self.about.ratings is not None:
            self._show_ratings(rest, self.about.ratings)

    def _show_ratings(self, shapes: list[Any], ratings: tuple[int, int, int]) -> None:
        r, ui = self.rect, self.ui
        dots = r.x + r.w - (1.5 * PAD + (MOST - 1) * SPACE + DOT / 2) * ui
        for k, (what, rating) in enumerate(zip(RATINGS, ratings, strict=True)):
            word, *circles = shapes[k * (MOST + 1) : (k + 1) * (MOST + 1)]
            y = r.y + r.h * (0.78 - 0.28 * k)
            word.text, word.font_size, word.anchor_x = what, SMALL * ui, "right"
            word.position = (dots - PAD * ui, y, 0)
            for i, circle in enumerate(circles):
                circle.radius = DOT / 2 * ui
                circle.position = (dots + i * SPACE * ui, y)
                circle.color = ACCENT if i < rating else OFF
