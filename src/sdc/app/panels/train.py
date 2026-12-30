"""Train: pick a goal, press the button, and a new driver learns by trial and error."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from sdc.app.layout import Column, Shown
from sdc.app.menu import Tab
from sdc.app.panels.common import follow_speed, note, speed_slider, starts
from sdc.app.widgets import (
    DIM,
    FAINT,
    SMALL,
    WARN,
    BigButton,
    Choice,
    Label,
    Slider,
    Spacer,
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
CUSTOM = "Custom"
CARS_LEARNING = (1, 4, 16, 64, 256)
CARS_SHOWN = (1, 4, 16, None)  # None: all of them
TRACKS = ["This one", "Random", "Mine", "Both"]
NEW_TRACK = {"exam": "Now and then", "lap": "When it can lap it"}


def train_tab(w: Window) -> Tab:
    names = [*GOALS, CUSTOM]
    about, progress = note(46), note(46, lines=2)
    start = BigButton("Start training", w.toggle_training)
    hint = "how much each one counts while it learns"
    problem = Label(hint, FAINT, size=SMALL)

    def goal_index() -> int:
        same = [i for i, (weights, _) in enumerate(GOALS.values()) if weights == w.goal]
        return names.index(CUSTOM) if own.on or not same else same[0]

    def pick(i: int) -> None:
        if names[i] != CUSTOM:  # a custom goal starts from the one picked before
            w.goal = GOALS[names[i]][0]
        for name, slider in sliders.items():
            slider.value = getattr(w.goal, name)
        own.show(names[i] == CUSTOM)

    def setter(name: str) -> Callable[[float], None]:
        def set_weight(value: float) -> None:
            try:
                w.goal = replace(w.goal, **{name: value})
                problem.text, problem.color = hint, FAINT
            except SettingsError as e:
                problem.text, problem.color = str(e)[:70], WARN

        return set_weight

    def learn_with(i: int) -> None:
        w.train_cars = CARS_LEARNING[i]

    def show_cars(i: int) -> None:
        w.train_shown = CARS_SHOWN[i]

    def start_together(on: bool) -> None:
        w.train_together = on

    learning = CARS_LEARNING.index(w.train_cars) if w.train_cars in CARS_LEARNING else -1

    def pick_tracks(i: int) -> None:
        w.train_tracks = TRACKS[i]
        when.show(w.train_tracks != "This one")

    def pick_when(i: int) -> None:
        w.new_track = list(NEW_TRACK)[i]

    sliders = {
        name: Slider(label, 0.0, most, getattr(w.goal, name), setter(name), form)
        for name, (label, most, form) in SLIDERS.items()
    }

    own = Shown(
        Column(*sliders.values(), problem),
        w.goal not in [g for g, _ in GOALS.values()],
        w.menu_changed,
    )
    goal = Choice(names, goal_index(), pick)
    changing = Choice(list(NEW_TRACK.values()), list(NEW_TRACK).index(w.new_track), pick_when)
    when = Shown(
        Column(Label("Move to another track", DIM), changing),
        w.train_tracks != "This one",
        w.menu_changed,
    )

    top = speed_slider(w)

    def update() -> None:
        follow_speed(top, w)
        goal.set(goal_index())
        about.text = "your own mix: move the sliders"
        if names[goal.index] != CUSTOM:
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
        own,
        Label("Tracks to practise on", DIM),
        Choice(TRACKS, TRACKS.index(w.train_tracks), pick_tracks),
        when,
        Label("Cars that learn", DIM),
        Choice([str(n) for n in CARS_LEARNING], learning, learn_with),
        Label("Cars you see", DIM),
        Choice([str(n or "All") for n in CARS_SHOWN], CARS_SHOWN.index(w.train_shown), show_cars),
        Label("Where they start", DIM),
        starts(w.train_together, start_together),
        top,
        Spacer(),
        start,
        progress,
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
