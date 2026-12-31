"""On top of the world: the watched car (speed, laps, lap times) and a training run's numbers."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from sdc.app import icons
from sdc.app.driver_card import title
from sdc.app.widgets import (
    ACCENT,
    DIM,
    EDGE,
    FACE,
    FAINT,
    FONT,
    GOOD,
    PAD,
    PANEL,
    RADIUS,
    ROW,
    TEXT,
    Rect,
    Widget,
    _fit,
)

if TYPE_CHECKING:
    from sdc.app.window import Window

WIDTH = 236  # points, of the training card
BAR_WIDTH = 640
COLUMNS = (0, 214, 302, 350, 434, 518)  # where each part of the bar starts
COLUMN = 60  # room the text of one needs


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
    detail: str  # which one
    speed: float  # m/s
    laps: float  # laps done, as a fraction
    lap: float | None = None  # seconds into this lap; None: not timed
    best: float | None = None
    track: str = ""
    paused: bool = False

    def columns(self) -> list[tuple[str, str]]:
        """What the bar says, a heading and a value each."""
        lap = (
            ("Lap driven", f"{self.laps % 1:.0%}")
            if self.lap is None
            else ("This lap", lap_time(self.lap))
        )
        return [
            ("Paused" if self.paused else self.role, shorten(self.detail)),
            ("Speed", f"{self.speed * 3.6:.0f} km/h"),
            ("Lap", f"{int(self.laps) + 1}"),
            lap,
            ("Best", lap_time(self.best)),
            ("Track", self.track),
        ]


def shorten(text: str, longest: int = 26) -> str:
    return text if len(text) <= longest else text[: longest - 3] + "..."


class HudBar(Widget):
    """The watched car, in a long bar at the top left: who drives, how fast, which lap."""

    def __init__(self) -> None:
        super().__init__()
        self.info = HudInfo("", "", 0.0, 0.0)
        self.room = math.inf  # the widest it may be, in pixels

    def measure(self, ui: float) -> tuple[float, float]:
        return min(BAR_WIDTH * ui, self.room), 1.9 * ROW * ui

    def show(self, info: HudInfo) -> None:
        self.info = info
        self.refresh()

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)
        self._rect(FACE, order=0)  # how far round the lap
        self._rect(ACCENT, order=1)
        for _ in COLUMNS:
            self._label(FAINT, bold=True, size=FONT * 0.75)
            self._label(TEXT, bold=True, size=FONT * 1.1)

    def refresh(self) -> None:
        if not self.built:
            return
        edge, face, track, fill = self.shapes[:4]
        labels = self.shapes[4:]
        r, ui = self.rect, self.ui
        pad = 1.6 * PAD * ui
        _fit(edge, r)
        _fit(face, r, inset=max(ui, 1))
        for k, ((head, value), start) in enumerate(zip(self.info.columns(), COLUMNS, strict=True)):
            x = r.x + pad + start * ui
            fits = x + COLUMN * ui < r.x + r.w
            name, number = labels[2 * k], labels[2 * k + 1]
            name.visible = number.visible = fits  # a narrow window drops the last ones
            name.text, name.font_size = head.upper(), FONT * 0.75 * ui
            name.color = ACCENT if head == "Paused" else FAINT
            name.position = (x, r.y + 1.35 * ROW * ui, 0)
            number.text, number.font_size = value, FONT * 1.1 * ui
            number.position = (x, r.y + 0.75 * ROW * ui, 0)
        thick = 2.5 * ui
        line = Rect(r.x + pad, r.y + 0.22 * ROW * ui, r.w - 2 * pad, thick)
        _fit(track, line)
        _fit(fill, Rect(line.x, line.y, line.w * (self.info.laps % 1), thick))


MOST_BARS, BARS_TALL = 24, 1.4  # how many, and how tall in rows
FLAG_TALL = 1.7  # rows, of the part that says how much of the track is solved
SOLVED = 0.9  # of the tries: time for another track


class StatsCard(Widget):
    """A titled card of name / value rows, e.g. a training run's progress."""

    def __init__(self, title: str, rows: int, width: float = WIDTH) -> None:
        super().__init__()
        self.title, self.rows, self.width = title, rows, width
        self.bars: Sequence[float] = ()
        self.lines: Sequence[tuple[str, str]] = [("", "")] * rows
        self.status = ""
        self.cleared: float | None = None
        self.flag: list[Any] = []
        self.flag_at: tuple[Any, ...] = ()

    def measure(self, ui: float) -> tuple[float, float]:
        return self.width * ui, (
            1.4 + FLAG_TALL + 0.8 * self.rows + BARS_TALL + 0.3
        ) * ROW * ui + 3.2 * PAD * ui

    def show(
        self,
        title: str,
        status: str,
        lines: Sequence[tuple[str, str]],
        bars: Sequence[float] = (),
        cleared: float | None = None,
    ) -> None:
        """`bars`: a bar for each, the last ones if there are many. `cleared`: the share of the
        tries that got round the track."""
        self.cleared = cleared
        self.title, self.status, self.lines, self.bars = title, status, lines, bars[-MOST_BARS:]
        self.refresh()

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)
        self._label(TEXT, bold=True)
        self._label(ACCENT, bold=True, size=FONT * 0.8)
        self._label(TEXT)
        self._label(TEXT, bold=True)
        self._rect(FACE)
        self._rect(ACCENT, order=1)
        for _ in range(self.rows):
            self._label(DIM)
            self._label(TEXT)
        for _ in range(MOST_BARS):
            self._rect(ACCENT)

    def refresh(self) -> None:
        if not self.built:
            return
        edge, face, title, status = self.shapes[:4]
        cells = self.shapes[8:]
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
        self._show_cleared(left, right, top - 1.5 * ROW * ui)
        for k, (name, value) in enumerate(self.lines[: self.rows]):
            y = top - (1.4 + FLAG_TALL + 0.8 * k) * ROW * ui
            label, number = cells[2 * k], cells[2 * k + 1]
            label.text, label.font_size, label.position = name, FONT * ui, (left, y, 0)
            number.text, number.font_size, number.anchor_x = value, FONT * ui, "right"
            number.position = (right, y, 0)
        step, most = (right - left) / MOST_BARS, max([*self.bars, 1.0])
        for k, bar in enumerate(cells[2 * self.rows :]):
            bar.visible = k < len(self.bars)
            if bar.visible:
                tall = max(BARS_TALL * ROW * ui * max(self.bars[k], 0) / most, 2 * ui)
                _fit(bar, Rect(left + k * step, r.y + pad, step * 0.75, tall))

    def _show_cleared(self, left: float, right: float, y: float) -> None:
        """A flag, the share of the tries that cleared this track, and a bar that fills up."""
        name, share, empty, full = self.shapes[4:8]
        ui, part = self.ui, self.cleared or 0.0
        solved = part >= SOLVED
        color, size = GOOD if solved else ACCENT, 0.7 * ROW * ui
        name.text, name.font_size = "Track solved" if solved else "Track cleared", FONT * ui
        name.position = (left + 1.4 * size, y, 0)
        share.text = "-" if self.cleared is None else f"{part:.0%}"
        share.font_size, share.anchor_x, share.position = FONT * ui, "right", (right, y, 0)
        line = Rect(left, y - 0.75 * ROW * ui, right - left, 4 * ui)
        _fit(empty, line)
        _fit(full, Rect(line.x, line.y, line.w * part, line.h))
        full.color = color
        if self.flag_at != (left, y, size, color):
            self._drop_flag()
            self.flag_at = (left, y, size, color)
            x = left + size / 2
            self.flag = icons.draw("tracks", x, y, size, color, self.batch, self._group(1))

    def _drop_flag(self) -> None:
        for shape in self.flag:
            shape.delete()
        self.flag, self.flag_at = [], ()

    def delete(self) -> None:
        self._drop_flag()
        super().delete()


def hud_info(w: Window) -> HudInfo:
    """What the card shows about the watched car."""
    sc, i, dt = w.scene, min(w.focus, w.scene.n - 1), w.env.agent_dt
    copies = f"{sc.n} cars" if sc.n > 1 else ""
    track = f"{w.track_index + 1} of {len(w.tracks)}"
    now = w.sim_time
    timing: Hashable = ("here", id(w.env), sc.track.spec.id)  # what the lap times are of
    if w.playback is not None:
        p = w.playback
        now, timing = p.t * dt, ("replay", p.run.name, p.transitions, p.track)
        role, detail = "Replay", ", ".join(filter(None, [title(p.run.name), copies]))
        track = f"test {p.track + 1} of {len(p.episodes)}"
    elif w.training is not None:
        now, timing = 0.0, None
        testing = w.training.phase in ("test drive", "last test")
        role, detail = "Taking a test" if testing else "Learning", copies
        track = "test" if testing else "practice"
    elif w.human and i == 0:
        role, detail = "You", "arrows and Space"
    elif w.agent is not None:
        role, detail = "AI driver", ", ".join(filter(None, [title(w.driver_name), copies]))
    else:
        role, detail = "No driver yet", copies
    w.lap_timer.update(sc.laps, now, timing)
    return HudInfo(
        role,
        detail,
        abs(float(sc.vx[i])),
        max(float(sc.laps[i]), 0.0),
        w.lap_timer.current(i, now) if timing else None,
        w.lap_timer.best_lap(i) if timing else None,
        track,
        w.paused,
    )
