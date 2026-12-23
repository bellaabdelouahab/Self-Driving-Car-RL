"""Small pictures of the tracks, a page at a time. Click one to drive it."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sdc.app.layout import Column, Row
from sdc.app.widgets import (
    ACCENT,
    CLEAR,
    DIM,
    FACE,
    RADIUS,
    SMALL,
    Button,
    Color,
    Label,
    Widget,
    _fit,
)
from sdc.simulator.track import Track

ACROSS, DOWN = 3, 2  # pictures on a page
WIDTH, HEIGHT = 104, 78  # of one, in points
CAPTION, EDGE = 16, 8  # points: room for the text, and around the shape
ROAD: Color = (196, 200, 208, 255)


class Thumbnail(Widget):
    """One track seen from above. Empty when there is no track for its place on the page."""

    interactive = True

    def __init__(self, on_click: Callable[[Thumbnail], None]) -> None:
        super().__init__()
        self.on_click = on_click
        self.track: Track | None = None
        self.active = False

    def measure(self, ui: float) -> tuple[float, float]:
        return WIDTH * ui, HEIGHT * ui

    def press(self, x: float, y: float) -> None:
        if self.track is not None:
            self.on_click(self)

    def set(self, track: Track | None, active: bool) -> None:
        if active != self.active:
            self.active = active
            self.refresh()
        if track is not self.track:
            self.track = track
            if self.batch is not None and self.shapes:
                self.build(self.batch, self.group)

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


class TrackPicker(Column):
    def __init__(self, tracks: list[Track], pick: Callable[[int], None]) -> None:
        self.tracks, self.pick = tracks, pick
        self.page, self.picked = 0, -1
        self.pictures = [Thumbnail(self._click) for _ in range(ACROSS * DOWN)]
        self.where = Label(" " * 14, DIM)
        back = Button("", lambda: self.turn(-1), icon="left")
        on = Button("", lambda: self.turn(1), icon="right")
        rows = [Row(*self.pictures[k * ACROSS : (k + 1) * ACROSS]) for k in range(DOWN)]
        super().__init__(*rows, Row(back, on, self.where, stretch=False))

    @property
    def pages(self) -> int:
        return max(1, -(-len(self.tracks) // len(self.pictures)))

    def turn(self, by: int) -> None:
        self.page = (self.page + by) % self.pages
        self.show(self.picked)

    def show(self, picked: int) -> None:
        """Mark the picked track, turning to its page when it has changed."""
        if picked != self.picked:
            self.picked = picked
            if picked >= 0:
                self.page = picked // len(self.pictures)
        first = self.page * len(self.pictures)
        for k, picture in enumerate(self.pictures, first):
            picture.set(self.tracks[k] if k < len(self.tracks) else None, k == picked)
        self.where.text = f"page {self.page + 1} of {self.pages}"

    def _click(self, picture: Thumbnail) -> None:
        self.pick(self.page * len(self.pictures) + self.pictures.index(picture))
