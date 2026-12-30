"""Pieces several panels use."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from sdc.app.fields import Pick
from sdc.app.layout import Collapsible, Column
from sdc.app.menu import Control
from sdc.app.widgets import DIM, Label, Slider, Toggle

if TYPE_CHECKING:
    from sdc.app.window import Window

CAMERAS = ["Whole track", "Follow car", "Behind car"]
SLOWEST, FASTEST = 5, 200  # km/h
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


def car_count(options: Sequence[int], now: int, on_change: Callable[[int], None]) -> Pick:
    """How many cars; `now` joins the list if it isn't one of the usual numbers."""
    counts = sorted({*options, now})
    return Pick("Cars", [str(n) for n in counts], counts.index(now), lambda i: on_change(counts[i]))


def starts(together: bool, pick: Callable[[bool], None]) -> Pick:
    """Where the cars start: all from one place, or anywhere on the track."""
    options = ["Same place", "Spread out"]
    return Pick("Start from", options, 0 if together else 1, lambda i: pick(i == 0))


def speed_slider(value: float, on_change: Callable[[float], None]) -> Slider:
    return Slider("Top speed", SLOWEST, FASTEST, value, on_change, "{:.0f} km/h", 5)


def more(w: Window, body: Column) -> Collapsible:
    """The folded "More options" row at the end of a panel."""
    return Collapsible("More options", body, w.menu_changed)


def controls(w: Window) -> list[Control]:
    """What you reach for whatever you're doing, so it stays in the bar."""

    def next_speed() -> None:
        w.set_speed(SPEEDS[(SPEEDS.index(w.speed) + 1) % len(SPEEDS)])

    def next_camera() -> None:
        now = camera_index(w)
        if now == 0:
            w.follow(True)
        elif now == 1:
            w.chase(True)
        else:
            w.chase(False)
            w.fit()

    return [
        Control(
            "Time",
            lambda: "Paused" if w.paused else "Pause",
            lambda: w.set_paused(not w.paused),
            lambda: "play" if w.paused else "pause",
            lit=lambda: w.paused,
        ),
        Control("Speed", lambda: SPEED_NAMES[SPEEDS.index(w.speed)], next_speed, lambda: "speed"),
        Control(
            "Sensors",
            lambda: "On" if w.world.show_sensors else "Off",
            lambda: w.world.set_sensors(not w.world.show_sensors),
            lambda: "sensors" if w.world.show_sensors else "sensors off",
        ),
        Control("View", lambda: CAMERAS[camera_index(w)], next_camera, lambda: "view"),
    ]


def camera_index(w: Window) -> int:
    return 2 if w.camera.chasing else 1 if w.camera.following else 0
