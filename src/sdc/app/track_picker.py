"""Small pictures of the tracks in a list that scrolls. Click one to drive it."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sdc.app.layout import Column, Row
from sdc.app.scrolling import ScrollBox
from sdc.app.widgets import (
    ACCENT,
    CLEAR,
    DIM,
    FACE,
    GAP,
    RADIUS,
    SMALL,
    Color,
    Widget,
    _fit,
)
from sdc.simulator.track import Track

ACROSS = 3  # pictures in a row
SHOWN = 2.5  # rows in view
WIDTH, HEIGHT = 104, 78  # of one, in points
CAPTION, EDGE = 16, 8  # points: room for the text, and around the shape
ROAD: Color = (196, 200, 208, 255)


class Thumbnail(Widget):
    """One track seen from above. Empty, without a track, to fill up the last row."""

    interactive = True

    def __init__(self, track: Track | None, on_click: Callable[[Thumbnail], None]) -> None:
        super().__init__()
        self.on_click = on_click
        self.track = track
        self.active = False

    def measure(self, ui: float) -> tuple[float, float]:
        return WIDTH * ui, HEIGHT * ui

    def press(self, x: float, y: float) -> None:
        if self.track is not None:
            self.on_click(self)

    def mark(self, active: bool) -> None:
        if active != self.active:
            self.active = active
            self.refresh()

    def fitted(self) -> tuple[np.ndarray, np.ndarray]:
        """The track's walls in pixels around (0, 0), as big as the picture allows."""
        assert self.track is not None
        left, right = self.track.left_wall, self.track.right_wall
        both = np.vstack([left, right])
        low, high = both.min(axis=0), both.max(axis=0)
        room = np.array([self.rect.w, self.rect.h - CAPTION * self.ui]) - 2 * EDGE * self.ui
        scale = float(np.min(room / (high - low)))
        middle = (low + high) / 2
        return (left - middle) * scale, (right - middle) * scale

    def make(self) -> None:
        from sdc.app.ribbon import Ribbon

        self._rect(CLEAR, radius=RADIUS * self.ui)
        self._rect(CLEAR, order=1, radius=RADIUS * self.ui)
        if self.track is None:
            return
        self._label(DIM, size=SMALL).text = f"{self.track.length:.0f} m"
        left, right = self.fitted()
        road = Ribbon(left, right, self.track.closed, ROAD, self.batch, self._group(2))
        self.shapes.append(road)

    def refresh(self) -> None:
        if not self.built:
            return
        r, ui = self.rect, self.ui
        frame, face = self.shapes[:2]
        _fit(frame, r)
        _fit(face, r, 2 * ui)
        if self.track is None:
            return
        frame.color = ACCENT if self.active else self.face_color()
        face.color = self.face_color(FACE)
        label, road = self.shapes[2:]
        label.position = (r.x + (r.w - label.content_width) / 2, r.y + CAPTION * ui / 2 + 2, 0)
        road.position = (r.x + r.w / 2, r.y + (r.h + CAPTION * ui) / 2)


class TrackPicker(ScrollBox):
    def __init__(self, tracks: list[Track], pick: Callable[[int], None]) -> None:
        self.tracks, self.pick = tracks, pick
        self.pictures: list[Thumbnail] = []
        self.picked = -1
        self.rows = Column()
        super().__init__(self.rows, tall=SHOWN * (HEIGHT + GAP))
        self.fill()

    def fill(self) -> bool:
        """Make pictures of new tracks. True if there were any."""
        if len(self.pictures) == len(self.tracks):
            return False
        self.rows.delete()
        done = self.pictures[: len(self.tracks)]
        new = [Thumbnail(t, self._click) for t in self.tracks[len(done) :]]
        self.pictures = done + new
        blanks = [Thumbnail(None, self._click) for _ in range(-len(self.tracks) % ACROSS)]
        cells = [*self.pictures, *blanks]
        self.rows.items = [Row(*cells[k : k + ACROSS]) for k in range(0, len(cells), ACROSS)]
        return True

    def show(self, picked: int) -> None:
        """Mark the picked track, and scroll to it when it has changed."""
        if picked == self.picked:
            return
        self.picked = picked
        for k, picture in enumerate(self.pictures):
            picture.mark(k == picked)
        if picked >= 0:
            self.reveal(self.pictures[picked])

    def _click(self, picture: Thumbnail) -> None:
        self.pick(self.pictures.index(picture))
