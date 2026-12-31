"""Train: pick a goal, press the button, and a new driver learns by trial and error."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from sdc.app.driver_card import title
from sdc.app.fields import NameBox, Pick
from sdc.app.layout import Column, Row, Shown
from sdc.app.live_training import FOREVER
from sdc.app.menu import Tab
from sdc.app.panels.common import car_count, more, note, speed_slider, starts
from sdc.app.widgets import (
    FAINT,
    SMALL,
    WARN,
    BigButton,
    Button,
    Label,
    Slider,
    Spacer,
)
from sdc.settings import SettingsError
from sdc.simulator.rewards import RewardWeights
from sdc.training.library import LONGEST_NAME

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
CUSTOM, NEW = "Custom", "A new driver"
TRAIN_STEPS = (250_000, 500_000, 1_000_000, 2_000_000, 5_000_000, FOREVER)
TEST_STEPS = (5_000, 10_000, 20_000, 50_000, 100_000, 250_000)
CARS_LEARNING = (1, 4, 16, 64, 256)
CARS_SHOWN = (None, 1, 4, 16)  # None: all of them
TRACKS = {
    "This one": "This track",
    "Random": "Random ones",
    "Mine": "My tracks",
    "Both": "Random and mine",
}
NEW_TRACK = {"exam": "After each test", "lap": "Once it can lap", "stay": "Only when I click"}


def step_name(steps: int) -> str:
    if steps >= FOREVER:
        return "Until I stop it"
    return f"{steps / 1e6:g}M steps" if steps >= 1e6 else f"{steps / 1e3:g}k steps"


def goal_name(goal: RewardWeights) -> str:
    return next((name for name, (weights, _) in GOALS.items() if weights == goal), CUSTOM)


def train_tab(w: Window) -> Tab:
    names = [*GOALS, CUSTOM]
    known = w.goal  # the one the sliders show
    about, progress = note(46), note(46, lines=2)
    start = BigButton("Start training", w.toggle_training)
    hint = "how much each one counts, also while it trains"
    problem = Label(hint, FAINT, size=SMALL)

    def goal_index() -> int:
        return names.index(CUSTOM if own.on else goal_name(w.goal))

    def pick(i: int) -> None:
        if names[i] != CUSTOM:  # a custom goal starts from the one picked before
            w.set_goal(GOALS[names[i]][0])
        show_goal()
        own.show(names[i] == CUSTOM)

    def show_goal() -> None:
        nonlocal known
        known = w.goal
        for name, slider in sliders.items():
            slider.set(getattr(w.goal, name))

    def setter(name: str) -> Callable[[float], None]:
        def set_weight(value: float) -> None:
            try:
                w.set_goal(replace(w.goal, **{name: value}))
                problem.text, problem.color = hint, FAINT
                if w.goal.time > (value if name == "time" else known.time):
                    problem.text = "Hurry follows, or parking would beat crashing"
                show_goal()
            except SettingsError as e:
                problem.text, problem.color = str(e)[:70], WARN

        return set_weight

    def learn_with(n: int) -> None:
        w.train_cars = n

    def show_cars(i: int) -> None:
        w.train_shown = CARS_SHOWN[i]

    def start_together(on: bool) -> None:
        w.train_together = on

    def drawn() -> list[int]:
        """Which of the tracks are yours."""
        return [i for i, t in enumerate(w.tracks) if not t.spec.id.startswith("gen-")]

    def places() -> list[str]:
        return [*TRACKS.values(), *(title(w.tracks[i].spec.id) for i in drawn())]

    def place_index() -> int:
        if w.train_tracks == "This one" and w.track_index in drawn():
            return len(TRACKS) + drawn().index(w.track_index)
        return list(TRACKS).index(w.train_tracks)

    def pick_tracks(i: int) -> None:
        if i >= len(TRACKS):
            w.pick_track(drawn()[i - len(TRACKS)])
            w.train_tracks = "This one"
            return
        tracks = list(TRACKS)[i]
        if tracks == "This one" and w.training is not None:
            w.keep_this_track()
        else:
            w.practise_on(tracks)

    def pick_when(i: int) -> None:
        w.practise_on(w.train_tracks, list(NEW_TRACK)[i])

    sliders = {
        name: Slider(label, 0.0, most, getattr(w.goal, name), setter(name), form)
        for name, (label, most, form) in SLIDERS.items()
    }

    own = Shown(
        Column(*sliders.values(), problem),
        goal_name(w.goal) == CUSTOM,
        w.menu_changed,
    )
    goal = Pick("Goal", names, goal_index(), pick)
    often = list(NEW_TRACK)
    changing = Pick("Change track", list(NEW_TRACK.values()), often.index(w.new_track), pick_when)
    when = Shown(
        changing,
        w.train_tracks != "This one",
        w.menu_changed,
    )

    top = speed_slider(w.top_speed, w.set_top_speed)

    def update() -> None:
        top.set(w.top_speed)
        if where.offer(places(), place_index()):
            w.menu_changed()
        when.show(w.train_tracks != "This one")
        if w.goal != known:  # a saved training was picked: it has its own
            show_goal()
            own.show(goal_name(w.goal) == CUSTOM)
        goal.set(goal_index())
        about.text = "your own mix: move the sliders"
        if names[goal.index] != CUSTOM:
            about.text = GOALS[names[goal.index]][1]
        training, saved = w.training, w.go_on_with
        asking = w.unnamed is not None
        if asking and not ask.on:
            name.value = ""
        rest.show(not asking)
        after.show(not asking)
        if asking and not ask.on:
            ask.show(True)
            w.menu.start_typing(name)
        ask.show(asking)
        if asking:
            about_name = "without a name it keeps the date"
            progress.text = (
                f"{w.train_status}\n{about_name}"  # always two lines, or the panel jumps
            )
            return
        choose.show(training is None)
        new.show(training is None and saved is None)
        live.show(training is not None or saved is None)
        if training is None:
            buttons.show(False)
        now = w.saved.index(saved) + 1 if saved in w.saved else 0
        moved = first.offer(starts_with(), now)
        moved |= tests.offer(list(map(step_name, often_tests())), often_tests().index(w.test_every))
        if length.offer(list(map(step_name, lengths())), lengths().index(w.train_steps)) or moved:
            w.menu_changed()
        if training is None and saved is not None:
            start.set_text("Continue training")
            record = (
                f"best {max(saved.best, 0):.1f} laps"
                if saved.best is not None
                else "not tested yet"
            )
            progress.text = (
                f"{saved.steps:,} steps done, {record}\n"
                f"{w.train_status or 'it goes on with the same tracks and car'}"
            )
            return
        if training is None:
            start.set_text("Start training")
            progress.text = (w.train_status and w.train_status + "\n ") or (
                "it starts knowing nothing. When it's done\n"
                "it takes the wheel and joins the Driver list"
            )
            return
        busy = training.stop_asked != 0
        buttons.show(not busy)
        if training.saving_since:
            start.set_text("Saving...  click to stop now")
        else:
            start.set_text("Last test...  click to skip" if busy else "Stop training")
        minutes, seconds = divmod(int(time.monotonic() - training.started), 60)
        best = training.numbers.get("best")
        tested = (
            f"best so far: {max(best, 0):.1f} laps on a test track" if best else "not tested yet"
        )
        progress.text = f"training for {minutes} min {seconds:02d} s\n{w.train_status or tested}"

    def often_tests() -> list[int]:
        return sorted({*TEST_STEPS, w.test_every})

    def pick_tests(i: int) -> None:
        w.set_test_every(often_tests()[i])

    def lengths() -> list[int]:
        return sorted({*TRAIN_STEPS, w.train_steps})

    def pick_length(i: int) -> None:
        w.set_train_steps(lengths()[i])

    def pick_start(i: int) -> None:
        w.choose_training(w.saved[i - 1] if i else None)

    def starts_with() -> list[str]:
        return [NEW, *(title(s.name) for s in w.saved)]

    # one step is one car driving for 1/20 of a second
    length = Pick("Train for", list(map(step_name, lengths())),
                  lengths().index(w.train_steps), pick_length)  # fmt: skip
    tests = Pick("Test it every", list(map(step_name, often_tests())),
                 often_tests().index(w.test_every), pick_tests)  # fmt: skip
    first = Pick("Start with", starts_with(), 0, pick_start)
    where = Pick("Practise on", places(), place_index(), pick_tracks)
    seen = Pick("Cars you see", [str(n or "All") for n in CARS_SHOWN],
                CARS_SHOWN.index(w.train_shown), show_cars)  # fmt: skip
    # a saved training keeps its cars; all the rest can change, also while it runs
    choose = Shown(first, True, w.menu_changed)
    new = Shown(
        car_count(CARS_LEARNING, w.train_cars, learn_with),
        True,
        w.menu_changed,
    )

    def give_name() -> None:
        w.menu.stop_typing()
        w.name_training(name.value)

    name = NameBox(LONGEST_NAME, give_name)
    question = Label("Saved. What should it be called?")
    ask = Shown(Column(question, name, BigButton("Done", give_name)), False, w.menu_changed)
    now_buttons = Row(Button("New track", w.practise_elsewhere), Button("Test now", w.test_now))
    buttons = Shown(now_buttons, False, w.menu_changed)
    live = Shown(Column(where, buttons, top), True, w.menu_changed)
    options = more(w, Column(when, starts(w.train_together, start_together), seen))
    rest = Shown(
        Column(choose, goal, about, own, new, live, tests, length, Spacer(), start),
        True,
        w.menu_changed,
    )
    after = Shown(options, True, w.menu_changed)
    body = Column(ask, rest, progress, after)
    return Tab(
        "Train",
        body,
        update,
        "Train a driver",
        "it learns by trial and error",
        icon="train",
        current=lambda: w.training is not None,
    )
