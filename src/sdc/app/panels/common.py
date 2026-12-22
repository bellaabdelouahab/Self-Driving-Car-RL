"""Pieces several panels use."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.layout import Collapsible, Column, Row
from sdc.app.widgets import DIM, Choice, Label, Toggle

if TYPE_CHECKING:
    from sdc.app.window import Window

CAMERAS = ["Whole track", "Follow", "Behind the car"]
SPEEDS = (1, 4, 0)  # 0 = as fast as it goes
SPEED_NAMES = ["1x", "4x", "max"]


def sync(toggle: Toggle, value: bool) -> None:
    """Show a value that can also change from the keyboard."""
    if toggle.value != value:
        toggle.value = value
        toggle.refresh()


def note(width: int = 44, lines: int = 1) -> Label:
    """Dim text that changes while the panel is open; the blanks reserve its room."""
    return Label("\n".join([" " * width] * lines), DIM)


def more(w: Window, body: Column) -> Collapsible:
    """The folded "More options" row at the end of a panel."""
    return Collapsible("More options", body, w.menu_changed)


def camera_choice(w: Window) -> Choice:
    def pick(i: int) -> None:
        if i == 0:
            w.chase(False)
            w.follow(False)
            w.fit()
        elif i == 1:
            w.follow(True)
        else:
            w.chase(True)

    return Choice(CAMERAS, camera_index(w), pick)


def camera_index(w: Window) -> int:
    return 2 if w.camera.chasing else 1 if w.camera.following else 0


def speed_choice(w: Window) -> tuple[Row, Choice]:
    speed = Choice(SPEED_NAMES, SPEEDS.index(w.speed), lambda i: w.set_speed(SPEEDS[i]))
    return Row(Label("Speed", DIM), speed), speed
