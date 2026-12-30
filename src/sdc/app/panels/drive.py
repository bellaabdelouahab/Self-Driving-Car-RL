"""Drive: you, with the arrow keys. The first click starts driving, with nothing in the way; the
second opens this panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.layout import Column
from sdc.app.menu import Tab
from sdc.app.panels.common import FASTEST, more, note, sync
from sdc.app.widgets import DIM, BigButton, Label, Slider, Toggle

if TYPE_CHECKING:
    from sdc.app.window import Window


def drive_tab(w: Window) -> Tab:
    steering = w.steering

    def set_sensitivity(value: float) -> None:
        steering.sensitivity = value

    def set_speed(value: float) -> None:
        steering.speed = value

    def set_pedals(value: float) -> None:
        steering.pedal_speed = value

    mine = steering.top_speed * 3.6
    top = Slider("Top speed", 5, FASTEST, mine, w.set_your_top_speed, "{:.0f} km/h", 5)
    slippery = Toggle(
        "Drive the AI's car: slippery, and things break",
        not steering.good_car,
        lambda on: w.set_good_car(not on),
    )
    start = BigButton("Stop driving", lambda: w.set_human(not w.human))
    how_far = Slider(
        "How far it steers", 0.4, 1.6, steering.sensitivity, set_sensitivity, "{:.0%}", 0.05
    )
    how_fast = Slider("How fast it steers", 0.5, 6.0, steering.speed, set_speed, "{:.1f}", 0.5)
    pedals = Slider(
        "How fast the pedals go down", 1.0, 8.0, steering.pedal_speed, set_pedals, "{:.1f}", 0.5
    )
    recording = Toggle("Record my drive", False, w.set_recording)
    status = note()

    def update() -> None:
        start.set_text("Stop driving" if w.human else "Start driving")
        sync(recording, w.recorder is not None)
        if w.recorder is not None:
            status.text = f"recording: {len(w.recorder)} steps"
        else:
            status.text = w.drive_status or "a new driver can learn from your recording"

    body = Column(
        Label("Space pulls the handbrake", DIM),
        start,
        top,
        more(w, Column(slippery, how_far, how_fast, pedals, recording, status)),
    )
    return Tab(
        "Drive",
        body,
        update,
        "You drive",
        "the first car, with the arrow keys",
        icon="drive",
        on_open=lambda: w.menu.show("Drive") if w.human else w.drive(),
        current=lambda: w.human,
    )
