"""Watch: the picked driver drives, one car or several."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.driver_card import title
from sdc.app.fields import NumberBox
from sdc.app.layout import Column
from sdc.app.menu import Tab
from sdc.app.panels.common import note, starts

if TYPE_CHECKING:
    from sdc.app.window import Window

MOST_CARS = 64


def watch_tab(w: Window) -> Tab:
    who = note()
    cars = NumberBox("Cars", 1, MOST_CARS, w.env.n, w.set_cars)

    def update() -> None:
        cars.set(w.env.n)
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
        cars,
        starts(w.together, w.set_together),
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
