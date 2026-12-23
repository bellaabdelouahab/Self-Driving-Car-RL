"""Train: pick a goal, press the button, and a new driver learns by trial and error."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from sdc.app.layout import Column, Row
from sdc.app.menu import Tab
from sdc.app.panels.common import SPEEDS, more, note, speed_choice, sync
from sdc.app.widgets import (
    DIM,
    FAINT,
    SMALL,
    WARN,
    BigButton,
    Choice,
    Heading,
    Label,
    Slider,
    Spacer,
    Toggle,
)
from sdc.settings import SettingsError
from sdc.simulator.rewards import RewardWeights

if TYPE_CHECKING:
    from sdc.app.window import Window

# what a driver can learn to do, and what it is rewarded for then. Race is what
# experiments/race.json trains with
GOALS: dict[str, tuple[RewardWeights, str]] = {
    "Race": (
        RewardWeights(speed=0.5, jerk=0.3, g_force=2.0),
        "fast laps, with a little care for the passengers",
    ),
    "Smooth": (
        RewardWeights(speed=0.2, jerk=1.0, g_force=4.0),
        "gentle steering and braking: a comfortable ride",
    ),
    "Drift": (
        RewardWeights(speed=0.3, drift=1.0),
        "slides sideways through the corners",
    ),
}
# a slider per reward: its name here, the most it goes to, and how it's shown
SLIDERS = {
    "progress": ("Finish laps", 2.0, "{:.2f}"),
    "speed": ("Go fast", 1.0, "{:.2f}"),
    "time": ("Hurry", 0.2, "{:.3f}"),
    "crash": ("Avoid crashes", 20.0, "{:.1f}"),
    "drift": ("Slide sideways", 2.0, "{:.2f}"),
    "jerk": ("Smooth inputs", 2.0, "{:.2f}"),
    "g_force": ("Gentle corners", 5.0, "{:.2f}"),
    "wall": ("Room to walls", 5.0, "{:.2f}"),
}
TRACK_CHOICES = ["Random", "Random + mine", "Only mine"]


def train_tab(w: Window) -> Tab:
    names = list(GOALS)
    about, progress = note(46), note(46, lines=2)
    start = BigButton("Start training", w.toggle_training)
    speed_line, speed = speed_choice(w)
    paused = Toggle("Paused", w.paused, w.set_paused)
    hint = "how much each one counts while it learns"
    problem = Label(hint, FAINT, size=SMALL)

    def goal_index() -> int:
        same = [i for i, (weights, _) in enumerate(GOALS.values()) if weights == w.goal]
        return same[0] if same else -1

    def pick(i: int) -> None:
        w.goal = GOALS[names[i]][0]
        for name, slider in sliders.items():
            slider.value = getattr(w.goal, name)
            slider.refresh()

    def setter(name: str) -> Callable[[float], None]:
        def set_weight(value: float) -> None:
            try:
                w.goal = replace(w.goal, **{name: value})
                problem.text, problem.color = hint, FAINT
            except SettingsError as e:
                problem.text, problem.color = str(e)[:70], WARN

        return set_weight

    goal = Choice(names, goal_index(), pick)
    sliders = {
        name: Slider(label, 0.0, most, getattr(w.goal, name), setter(name), form)
        for name, (label, most, form) in SLIDERS.items()
    }

    def update() -> None:
        goal.set(goal_index())
        speed.set(SPEEDS.index(w.speed))
        sync(paused, w.paused)
        about.text = "your own mix, see More options"
        if goal.index >= 0:
            about.text = GOALS[names[goal.index]][1]
        training = w.training
        if training is None:
            start.set_text("Start training")
            progress.text = w.train_status or (
                "it starts knowing nothing. When it's done\n"
                "it takes the wheel and joins the Driver list"
            )
            return
        start.set_text("Saving...  click to stop now" if training.stop_asked else "Stop training")
        minutes, seconds = divmod(int(time.monotonic() - training.started), 60)
        best = training.numbers.get("best")
        tested = f"best so far: {best:.1f} laps on a test track" if best else "not tested yet"
        progress.text = f"training for {minutes} min {seconds:02d} s\n{tested}"

    body = Column(
        Label("What should it learn?", DIM),
        goal,
        about,
        Spacer(),
        start,
        progress,
        more(
            w,
            Column(
                Label("Tracks to practise on", DIM),
                Choice(TRACK_CHOICES, w.train_tracks_mode, w.set_train_tracks),
                Row(paused, speed_line),
                Heading("Fine-tune the goal"),
                *sliders.values(),
                problem,
            ),
        ),
    )
    return Tab(
        "Train",
        body,
        update,
        "Train a new driver",
        "it learns by trial and error",
        icon="train",
        current=lambda: w.training is not None,
    )
