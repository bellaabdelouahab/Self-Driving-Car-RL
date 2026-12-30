"""Drive: you, with the arrow keys. The first click starts driving, with nothing in the way; the
second opens this panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.fields import NumberBox, Pick
from sdc.app.layout import Column
from sdc.app.menu import Tab
from sdc.app.panels.common import FASTEST, SLOWEST, more, note, sync
from sdc.app.widgets import BigButton, Slider, Toggle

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
    top = NumberBox("Top speed", SLOWEST, FASTEST, mine, w.set_your_top_speed, "km/h")
    cars = ["Good tyres", "Like the AI's"]  # slippery, and things break
    car = Pick("Your car", cars, 0 if steering.good_car else 1, lambda i: w.set_good_car(i == 0))
    start = BigButton("Stop driving", lambda: w.set_human(not w.human))
    how_far = Slider(
        "Steering range", 0.4, 1.6, steering.sensitivity, set_sensitivity, "{:.0%}", 0.05
    )
    how_fast = Slider("Steering speed", 0.5, 6.0, steering.speed, set_speed, "{:.1f}", 0.5)
    pedals = Slider("Pedal speed", 1.0, 8.0, steering.pedal_speed, set_pedals, "{:.1f}", 0.5)
    recording = Toggle("Record my drive", False, w.set_recording)
    status = note()

    def update() -> None:
        top.set(steering.top_speed * 3.6)
        start.set_text("Stop driving" if w.human else "Start driving")
        sync(recording, w.recorder is not None)
        if w.recorder is not None:
            status.text = f"recording: {len(w.recorder)} steps"
        else:
            status.text = w.drive_status or "a new driver can learn from your recording"

    body = Column(
        start,
        top,
        more(w, Column(car, how_far, how_fast, pedals, recording, status)),
    )
    return Tab(
        "Drive",
        body,
        update,
        "You drive",
        "arrow keys, and Space for the handbrake",
        icon="drive",
        on_open=lambda: w.menu.show("Drive") if w.human else w.drive(),
        current=lambda: w.human,
    )
