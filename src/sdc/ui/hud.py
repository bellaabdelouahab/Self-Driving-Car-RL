"""Heads-up cards: the watched car (speed, laps, lap times) and a training run's numbers."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from sdc.ui.widgets import (
    ACCENT,
    DIM,
    EDGE,
    FACE,
    FAINT,
    FONT,
    ON_ACCENT,
    PAD,
    PANEL,
    RADIUS,
    ROW,
    SMALL,
    TEXT,
    Rect,
    Widget,
    _fit,
    text_width,
)

BIG = 2.8 * FONT  # the speed
WIDTH = 236  # points


def lap_time(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:04.1f}"


class LapTimer:
    """Lap times per car from their lap counts and a clock in sim seconds.

    A lap ends when a car's count passes a whole number; a count that drops (a new episode,
    a replay starting over) starts the lap again. `key` names what's being timed, and a new
    one forgets the old best laps."""

    def __init__(self) -> None:
        self.key: Hashable = None
        self.reset(0, 0.0)

    def reset(self, n: int, now: float) -> None:
        self.prev = np.zeros(n)
        self.start = np.full(n, now)
        self.best = np.full(n, np.inf)

    def update(self, laps: np.ndarray, now: float, key: Hashable = None) -> None:
        laps = np.asarray(laps, dtype=float)
        if key != self.key or len(laps) != len(self.prev):
            self.key = key
            self.reset(len(laps), now)
        finished = np.floor(laps) > np.floor(self.prev)
        self.best = np.where(finished, np.minimum(self.best, now - self.start), self.best)
        restart = finished | (laps < self.prev - 0.5) | (now < self.start)
        self.start = np.where(restart, now, self.start)
        self.prev = laps

    def current(self, car: int, now: float) -> float:
        return now - float(self.start[car])

    def best_lap(self, car: int) -> float | None:
        best = float(self.best[car])
        return best if math.isfinite(best) else None


@dataclass
class HudInfo:
    role: str  # who's driving, e.g. "AI driver"
    detail: str  # which car, which replay
    speed: float  # m/s
    laps: float  # laps done, as a fraction
    lap: float | None = None  # seconds into this lap; None: not timed
    best: float | None = None
    track: str = ""
    note: str = ""
    paused: bool = False


class HudCard(Widget):
    """The watched car, top left: who drives, how fast, which lap."""

    def __init__(self) -> None:
        super().__init__()
        self.info = HudInfo("", "", 0.0, 0.0)

    def measure(self, ui: float) -> tuple[float, float]:
        return WIDTH * ui, 7.2 * ROW * ui

    def show(self, info: HudInfo) -> None:
        self.info = info
        self.refresh()

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)
        self._rect(ACCENT, order=0, radius=RADIUS * self.ui)  # paused badge
        self._rect(FACE, order=0)  # lap bar track
        self._rect(ACCENT, order=1)  # lap bar fill
        self._label(DIM, bold=True, size=FONT * 0.8)  # role
        self._label(ON_ACCENT, bold=True, size=FONT * 0.75)  # badge text
        self._label(TEXT)  # detail
        self._label(TEXT, bold=True, size=BIG)  # speed
        self._label(DIM)  # m/s
        self._label(DIM)  # km/h
        for _ in range(3):
            self._label(FAINT, bold=True, size=FONT * 0.75)  # column heads
            self._label(TEXT, size=FONT * 1.15)  # column values
        self._label(FAINT, size=SMALL)  # footer

    def refresh(self) -> None:
        if not self.built:
            return
        edge, face, badge, track, fill, role, badge_text, detail, speed, unit, kmh = self.shapes[
            :11
        ]
        columns = self.shapes[11:17]
        footer = self.shapes[17]
        s, r, ui = self.info, self.rect, self.ui
        pad = 1.6 * PAD * ui
        left, right, top = r.x + pad, r.x + r.w - pad, r.y + r.h - pad
        _fit(edge, r)
        _fit(face, r, inset=max(ui, 1))

        role.text, role.font_size = s.role.upper(), FONT * 0.8 * ui
        role.position = (left, top - 0.35 * ROW * ui, 0)
        badge_text.text, badge_text.font_size = "PAUSED", FONT * 0.75 * ui
        bw = text_width("PAUSED", ui, FONT * 0.75) + PAD * ui
        badge_box = Rect(right - bw, top - 0.7 * ROW * ui, bw, 0.7 * ROW * ui)
        _fit(badge, badge_box)
        badge_text.anchor_x = "center"
        badge_text.position = (badge_box.x + bw / 2, badge_box.y + badge_box.h / 2, 0)
        badge.visible = badge_text.visible = s.paused

        detail.text, detail.font_size = s.detail, FONT * ui
        detail.position = (left, top - 1.15 * ROW * ui, 0)

        y = top - 2.45 * ROW * ui
        number = f"{s.speed:.1f}"
        speed.text, speed.font_size = number, BIG * ui
        speed.anchor_y = "baseline"
        speed.position = (left, y - 0.45 * ROW * ui, 0)
        after = left + speed.content_width + 0.6 * PAD * ui
        unit.text, unit.font_size = "m/s", FONT * ui
        unit.anchor_y = "baseline"
        unit.position = (after, y - 0.45 * ROW * ui, 0)
        kmh.text, kmh.font_size = f"{s.speed * 3.6:.0f} km/h", FONT * ui
        kmh.anchor_y, kmh.anchor_x = "baseline", "right"
        kmh.position = (right, y - 0.45 * ROW * ui, 0)

        heads = ("LAP", "THIS LAP", "BEST")
        lap_no = f"{int(s.laps) + 1}"
        values = (lap_no, lap_time(s.lap), lap_time(s.best))
        if s.lap is None:  # not timed: how far round instead
            values = (lap_no, f"{s.laps % 1:.0%}", "--")
            heads = ("LAP", "ROUND", "BEST")
        col_w = (right - left) / 3
        y = top - 3.75 * ROW * ui
        for k in range(3):
            head, value = columns[2 * k], columns[2 * k + 1]
            head.text, head.font_size = heads[k], FONT * 0.75 * ui
            head.position = (left + k * col_w, y, 0)
            value.text, value.font_size = values[k], FONT * 1.15 * ui
            value.position = (left + k * col_w, y - 0.75 * ROW * ui, 0)

        bar_y, thick = top - 5.15 * ROW * ui, 3 * ui
        _fit(track, Rect(left, bar_y, right - left, thick))
        _fit(fill, Rect(left, bar_y, (right - left) * (s.laps % 1), thick))

        footer.text, footer.font_size = s.note or s.track, SMALL * ui
        footer.position = (left, r.y + pad + 0.2 * ROW * ui, 0)


class StatsCard(Widget):
    """A titled card of name / value rows, e.g. a training run's progress."""

    def __init__(self, title: str, rows: int, width: float = WIDTH) -> None:
        super().__init__()
        self.title, self.rows, self.width = title, rows, width
        self.lines: Sequence[tuple[str, str]] = [("", "")] * rows
        self.status = ""

    def measure(self, ui: float) -> tuple[float, float]:
        return self.width * ui, (1.4 + 0.8 * self.rows) * ROW * ui + 3.2 * PAD * ui

    def show(self, title: str, status: str, lines: Sequence[tuple[str, str]]) -> None:
        self.title, self.status, self.lines = title, status, lines
        self.refresh()

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)
        self._label(TEXT, bold=True)
        self._label(ACCENT, bold=True, size=FONT * 0.8)
        for _ in range(self.rows):
            self._label(DIM)
            self._label(TEXT)

    def refresh(self) -> None:
        if not self.built:
            return
        edge, face, title, status = self.shapes[:4]
        cells = self.shapes[4:]
        r, ui = self.rect, self.ui
        pad = 1.6 * PAD * ui
        left, right, top = r.x + pad, r.x + r.w - pad, r.y + r.h - pad
        _fit(edge, r)
        _fit(face, r, inset=max(ui, 1))
        title.text, title.font_size = self.title, FONT * ui
        title.position = (left, top - 0.4 * ROW * ui, 0)
        status.text, status.font_size = self.status.upper(), FONT * 0.8 * ui
        status.anchor_x = "right"
        status.position = (right, top - 0.4 * ROW * ui, 0)
        for k, (name, value) in enumerate(self.lines[: self.rows]):
            y = top - (1.4 + 0.8 * k) * ROW * ui
            label, number = cells[2 * k], cells[2 * k + 1]
            label.text, label.font_size, label.position = name, FONT * ui, (left, y, 0)
            number.text, number.font_size, number.anchor_x = value, FONT * ui, "right"
            number.position = (right, y, 0)
