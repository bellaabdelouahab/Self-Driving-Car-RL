"""Car: change the car under the driver while it drives, and see whether it copes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from sdc.app.layout import Column
from sdc.app.menu import Tab
from sdc.app.panels.common import follow_speed, note, speed_slider, sync
from sdc.app.widgets import DIM, Button, Choice, Label, Slider, Toggle
from sdc.drivers.memory import GUESSES
from sdc.simulator.car_condition import Tuning

if TYPE_CHECKING:
    from sdc.app.window import Window

PULLS = (0.15, 0.0, -0.15)  # steering off-centre: left, none, right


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
    top = speed_slider(w)
    brakes = Slider("Brakes", 0.1, 1.5, t.brakes, setter("brakes"), "{:.0%}", 0.05)
    power = Slider("Motor power", 0.5, 1.5, t.power, setter("power"), "{:.0%}", 0.05)
    pull = Choice(
        ["To the left", "No fault", "To the right"],
        PULLS.index(t.pull),
        lambda i: setter("pull")(PULLS[i]),
    )
    drift = Toggle("Tyres can slide", w.env.settings.drift, w.set_drift)
    hint = note(46)

    def update() -> None:
        now = w.tuning
        for slider, value in ((grip, now.grip), (brakes, now.brakes), (power, now.power)):
            if slider.value != value:
                slider.value = value
                slider.refresh()
        follow_speed(top, w)
        pull.set(PULLS.index(now.pull))
        sync(drift, w.env.settings.drift)
        felt = felt_grip(w)
        if w.training is not None:
            hint.text = "only the top speed reaches the ones training"
        elif felt is not None:
            hint.text = f"the driver isn't told: it feels {felt:.0%} grip"
        elif not w.env.settings.drift and w.tuning.grip != 1:
            hint.text = "grip only matters when tyres can slide"
        elif w.tuning != Tuning():
            hint.text = "the driver isn't told what you changed"
        else:
            hint.text = "the car as built"

    body = Column(
        top,
        grip,
        brakes,
        power,
        Label("Steering fault: it drifts to one side by itself", DIM),
        pull,
        drift,
        hint,
        Button("Back to normal", lambda: w.set_tuning(Tuning())),
    )
    return Tab("Car", body, update, "The car", "change it while it drives", icon="car",
               picked=lambda: "as built" if w.tuning == Tuning() else "changed")  # fmt: skip
