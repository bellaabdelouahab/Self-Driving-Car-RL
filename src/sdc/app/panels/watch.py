"""Watch: the picked driver drives, one car or several."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.driver_card import title
from sdc.app.layout import Column
from sdc.app.menu import Tab
from sdc.app.panels.common import note, starts
from sdc.app.widgets import DIM, Choice, Label, Toggle

if TYPE_CHECKING:
    from sdc.app.window import Window

CAR_COUNTS = (1, 2, 4, 8, 16)


def watch_tab(w: Window) -> Tab:
    who = note()
    sensors = Toggle("Show what it senses", w.world.show_sensors, w.world.set_sensors)
    shown = CAR_COUNTS.index(w.env.n) if w.env.n in CAR_COUNTS else -1
    cars = Choice([str(n) for n in CAR_COUNTS], shown, lambda i: w.set_cars(CAR_COUNTS[i]))

    def update() -> None:
        cars.set(CAR_COUNTS.index(w.env.n) if w.env.n in CAR_COUNTS else -1)
        if w.training is not None:
            who.text = "a new driver is learning: stop it in Train"
        elif w.loader.name:
            who.text = f"loading {title(w.loader.name)}..."
        elif w.playback is not None:
            who.text = f"a recorded test of {title(w.playback.run.name)}"
        elif w.driver_name:
            who.text = f"{title(w.driver_name)} is driving; pick another in Driver"
        else:
            who.text = "pick a driver first, in Driver"

    body = Column(
        who,
        Label("Copies on the track (they can't hit each other)", DIM),
        cars,
        Label("Where they start", DIM),
        starts(w.together, w.set_together),
        sensors,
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
