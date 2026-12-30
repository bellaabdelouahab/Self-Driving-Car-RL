"""Car: change the car under the driver while it drives, and see whether it copes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from sdc.app.fields import Pick
from sdc.app.layout import Column
from sdc.app.menu import Tab
from sdc.app.panels.common import more, note, speed_slider, sync
from sdc.app.widgets import Button, Slider, Toggle
from sdc.drivers.memory import GUESSES
from sdc.simulator.car_condition import Tuning

if TYPE_CHECKING:
    from sdc.app.window import Window

PULLS = (0.0, 0.15, -0.15)  # steering off-centre: none, left, right


def felt_grip(w: Window) -> float | None:
    """How much grip the watched car's driver thinks it has, if it has a memory that guesses."""
    guesses = getattr(w.agent, "guesses", None)
    if guesses is None or getattr(w.agent, "first_design", False) or w.focus >= len(guesses):
        return None
    return 1 + float(guesses[w.focus, GUESSES.index("grip")])


def car_tab(w: Window) -> Tab:
    def setter(name: str) -> Callable[[float], None]:
        return lambda value: w.set_tuning(replace(w.tuning, **{name: value}))

    t = w.tuning
    grip = Slider("Tyre grip", 0.4, 1.5, t.grip, setter("grip"), "{:.0%}", 0.05)
    top = speed_slider(w.top_speed, w.set_top_speed)
    brakes = Slider("Brakes", 0.1, 1.5, t.brakes, setter("brakes"), "{:.0%}", 0.05)
    power = Slider("Motor power", 0.5, 1.5, t.power, setter("power"), "{:.0%}", 0.05)
    faults = ["None", "Pulls left", "Pulls right"]
    pull = Pick("Steering fault", faults, PULLS.index(t.pull), lambda i: setter("pull")(PULLS[i]))
    drift = Toggle("Tyres can slide", w.slides, w.set_drift)
    hint = note(46)

    def update() -> None:
        now = w.tuning
        for slider, value in ((grip, now.grip), (brakes, now.brakes), (power, now.power)):
            slider.set(value)
        top.set(w.top_speed)
        pull.set(PULLS.index(now.pull))
        sync(drift, w.slides)
        felt = felt_grip(w)
        if not w.slides and w.tuning.grip != 1:
            hint.text = "grip only matters when tyres can slide"
        elif w.training is not None:
            hint.text = "the cars training change too, and learn to cope"
        elif felt is not None:
            hint.text = f"the driver isn't told: it feels {felt:.0%} grip"
        elif w.tuning != Tuning():
            hint.text = "the driver isn't told what you changed"
        else:
            hint.text = "the car as built"

    body = Column(
        top,
        grip,
        drift,
        hint,
        Button("Back to normal", lambda: w.set_tuning(Tuning())),
        more(w, Column(brakes, power, pull)),
    )
    return Tab("Car", body, update, "The car", "change it while it drives", icon="car",
               picked=lambda: "as built" if w.tuning == Tuning() else "changed")  # fmt: skip
