"""Watch: the picked driver drives; how fast, from where you see it, and how many copies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.layout import Column, Row
from sdc.app.menu import Tab
from sdc.app.panels.common import (
    SPEEDS,
    camera_choice,
    camera_index,
    note,
    speed_choice,
    sync,
)
from sdc.app.widgets import DIM, Choice, Label, Toggle

if TYPE_CHECKING:
    from sdc.app.window import Window

CAR_COUNTS = (1, 2, 4, 8, 16)


def watch_tab(w: Window) -> Tab:
    who = note()
    speed_line, speed = speed_choice(w)
    camera = camera_choice(w)
    paused = Toggle("Paused", w.paused, w.set_paused)
    sensors = Toggle("Show what it senses", w.world.show_sensors, w.world.set_sensors)
    shown = CAR_COUNTS.index(w.env.n) if w.env.n in CAR_COUNTS else -1
    cars = Choice([str(n) for n in CAR_COUNTS], shown, lambda i: w.set_cars(CAR_COUNTS[i]))

    def update() -> None:
        speed.set(SPEEDS.index(w.speed))
        camera.set(camera_index(w))
        sync(paused, w.paused)
        cars.set(CAR_COUNTS.index(w.env.n) if w.env.n in CAR_COUNTS else -1)
        if w.training is not None:
            who.text = "a new driver is learning: stop it in Train"
        elif w.loader.name:
            who.text = f"loading {w.loader.name}..."
        elif w.playback is not None:
            who.text = f"a recorded exam of {w.playback.run.name}"
        elif w.driver_name:
            who.text = f"{w.driver_name} is driving; pick another in Driver"
        else:
            who.text = "pick a driver first, in Driver"

    body = Column(
        who,
        speed_line,
        camera,
        Row(paused, sensors),
        Label("Copies on the track (they can't hit each other)", DIM),
        cars,
    )
    return Tab(
        "Watch",
        body,
        update,
        "Watch it drive",
        icon="watch",
        on_open=w.watch,
        current=lambda: w.training is None and not w.human and w.agent is not None,
    )
