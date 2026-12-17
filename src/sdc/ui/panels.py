"""The viewer's menu panels, one per mode. Each reads and changes the viewer it's given."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from sdc.paths import runs_dir
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.rewards import RewardWeights
from sdc.training.library import RunInfo, list_runs
from sdc.ui.editor import WIDTH_RANGE
from sdc.ui.menu import Tab
from sdc.ui.themes import THEMES
from sdc.ui.widgets import (
    DIM,
    FAINT,
    SMALL,
    WARN,
    Button,
    Choice,
    Collapsible,
    Column,
    Cycle,
    Heading,
    Label,
    Row,
    Slider,
    Spacer,
    Toggle,
)

if TYPE_CHECKING:
    from sdc.ui.viewer import Viewer

CAR_COUNTS = (1, 2, 4, 8, 16)
TRACK_CHOICES = ["generated tracks", "generated + my tracks", "only my tracks"]
SPEEDS = (1, 4, 0)  # 0 = as fast as it goes
SPEED_NAMES = ["1x", "4x", "max"]
UI_SCALES = (0.75, 1.0, 1.25, 1.5, 2.0)
# slider ranges per weight: (max, display format)
WEIGHT_RANGES = {
    "progress": (2.0, "{:.2f}"),
    "speed": (1.0, "{:.2f}"),
    "time": (0.2, "{:.3f}"),
    "crash": (20.0, "{:.1f}"),
    "drift": (2.0, "{:.2f}"),
    "jerk": (2.0, "{:.2f}"),
    "g_force": (5.0, "{:.2f}"),
}
# Goals for a new driver. Race is what experiments/jax/race_gpu.json trains with; Smooth
# pays more for gentle controls and low g-forces; Drift pays for sliding the rear.
GOALS: dict[str, tuple[RewardWeights, str]] = {
    "Race": (
        RewardWeights(speed=0.5, jerk=0.3, g_force=2.0),
        "fast laps, a little care for the passengers",
    ),
    "Smooth": (
        RewardWeights(speed=0.2, jerk=1.0, g_force=4.0),
        "gentle steering and braking, a comfortable ride",
    ),
    "Drift": (
        RewardWeights(speed=0.3, drift=1.0),
        "slides through the corners (turns drift physics on)",
    ),
}


DEFAULT = RewardWeights()


def sync(toggle: Toggle, value: bool) -> None:
    """Show a value that can also change from the keyboard."""
    if toggle.value != value:
        toggle.value = value
        toggle.refresh()


def note(width: int = 44) -> Label:
    """A dim line whose text changes every frame; the blanks reserve its width for layout."""
    return Label(" " * width, DIM)


def best_index(r: RunInfo) -> int:
    """Index of the run's best evaluation that has a recording."""
    recorded = r.recorded()
    scores = {int(row["transitions"]): row["laps"] for row in r.evals}
    return max(range(len(recorded)), key=lambda k: scores.get(recorded[k], -1.0))


def playback_row(v: Viewer) -> tuple[Row, Callable[[], None]]:
    """Pause and speed, shared by the modes that show cars moving."""
    paused = Toggle("Paused", v.paused, v.set_paused)
    speed = Choice(SPEED_NAMES, SPEEDS.index(v.speed), lambda i: v.set_speed(SPEEDS[i]))

    def update() -> None:
        sync(paused, v.paused)
        speed.set(SPEEDS.index(v.speed))

    return Row(paused, speed), update


def watch_tab(v: Viewer) -> Tab:
    """Runs on disk: let one drive live, or replay what its tests drove, the best or any
    point in training."""
    runs: list[RunInfo] = []
    chosen = {"run": 0, "eval": -1}  # eval: index into the run's recorded evaluations
    name = Label(" " * 30, bold=True)
    about = Label("\n".join(" " * 52 for _ in range(2)), DIM)
    watching = note(width=52)
    follow = Toggle("Follow", v.camera.following, v.follow)
    chase = Toggle("Chase view", v.camera.chasing, v.chase)
    playback, update_playback = playback_row(v)

    def run() -> RunInfo | None:
        return runs[chosen["run"]] if runs else None

    def refresh() -> None:
        current = run()
        before = current.name if current else None
        runs[:] = list_runs(runs_dir())
        names = [r.name for r in runs]
        chosen["run"] = names.index(before) if before in names else 0

    def step_run(by: int) -> Callable[[], None]:
        def go() -> None:
            refresh()
            if runs:
                chosen["run"] = (chosen["run"] + by) % len(runs)
                chosen["eval"] = -1

        return go

    def show(index: int | None = None) -> None:
        r = run()
        if r is None:
            return
        recorded = r.recorded()
        if not recorded:
            v.library_status = f"{r.name} has no recorded test drives; watch it live"
            return
        chosen["eval"] = (best_index(r) if index is None else index) % len(recorded)
        v.watch_recording(r, recorded[chosen["eval"]])

    def step_eval(by: int) -> Callable[[], None]:
        def go() -> None:
            r = run()
            if r is not None and r.recorded():
                show((chosen["eval"] if chosen["eval"] >= 0 else best_index(r)) + by)

        return go

    def update() -> None:
        update_playback()
        sync(follow, v.camera.following)
        sync(chase, v.camera.chasing)
        r = run()
        if r is None:
            name.text = "No trained drivers yet"
            about.text = "teach one in Teach, or bring one in with\nsdc import <run folder or .zip>"
        else:
            name.text = f"{r.name}   {chosen['run'] + 1} of {len(runs)}"
            best_row = r.best
            result = f"best {best_row['laps']:.2f} laps" if best_row else "not evaluated yet"
            about.text = f"{result}, after {r.transitions:,} steps of practice\n"
            about.text += f"{r.algorithm.upper()}, drift {'on' if r.drift else 'off'}"
        if v.library_status:
            watching.text = v.library_status
        elif v.playback is not None:
            pb = v.playback
            score = next(
                (row["laps"] for row in pb.run.evals if row["transitions"] == pb.transitions), None
            )
            shown = f", {score:.2f} laps" if score is not None else ""
            watching.text = f"replaying its test at {pb.transitions:,} steps{shown}"
        elif v.agent is not None:
            watching.text = f"{v.driver_name or 'a trained driver'} is driving live"
        else:
            watching.text = "pick a driver, then watch it"

    def live() -> None:
        r = run()
        if r is not None:
            v.watch_live(r)

    refresh()
    primary = Button("Watch it drive", live)
    primary.active = True
    body = Column(
        Heading("Trained drivers"),
        Row(name, Button("<", step_run(-1)), Button(">", step_run(1)), stretch=False),
        about,
        Spacer(),
        Row(primary, Button("Replay its best test", show)),
        Row(Button("< Earlier test", step_eval(-1)), Button("Later test >", step_eval(1))),
        watching,
        Heading("While it drives"),
        playback,
        Row(follow, chase),
        Row(
            Button("Next car", v.next_car, key="Tab"),
            Button("Next track", v.next_track, key="N"),
            Button("Stop replay", v.stop_playback),
        ),
    )
    return Tab("Watch", body, update, "Watch a trained driver", "live, or replays of its tests")


def drive_tab(v: Viewer) -> Tab:
    p, car = v.env.params, v.env.car
    status = note(width=40)
    driving = Toggle("I'm driving car 1", v.human, v.set_human)
    chase = Toggle("Chase view", v.camera.chasing, v.chase)
    drift = Toggle("Drift physics", v.env.settings.drift, v.set_drift)
    recording = Toggle("Record my drive", False, v.set_recording)
    st = v.steering

    def set_sensitivity(value: float) -> None:
        st.sensitivity = value

    def set_steer_speed(value: float) -> None:
        st.speed = value

    def update() -> None:
        sync(driving, v.human)
        sync(chase, v.camera.chasing)
        sync(drift, v.env.settings.drift)
        sync(recording, v.recorder is not None)
        steps = len(v.recorder) if v.recorder is not None else 0
        if v.recorder is not None:
            status.text = f"recording: {steps} steps"
        else:
            status.text = v.demo_status or "a recording can teach a new driver"

    body = Column(
        Row(driving, chase),
        Label("arrows steer and drive, Space is the handbrake", FAINT, size=SMALL),
        Heading("Steering"),
        Slider("Sensitivity", 0.2, 1.0, st.sensitivity, set_sensitivity, "{:.0%}", 0.05),
        Slider("Turn speed", 0.5, 6.0, st.speed, set_steer_speed, "{:.1f}/s", 0.5),
        Heading("Car"),
        Label(
            f"{car.profile.id}, {p.length:.2f} x {p.width:.2f} m, {p.mass:.1f} kg, "
            f"up to {p.max_speed:.1f} m/s",
            DIM,
        ),
        drift,
        Label("tyres slide, and Space locks the rear", FAINT, size=SMALL),
        Heading("Demonstration"),
        recording,
        status,
    )
    return Tab("Drive", body, update, "Drive yourself", "take the wheel of car 1")


def teach_tab(v: Viewer) -> Tab:
    weights = {name: float(w) for name, w in zip(rewards.TERMS, v.env.weights, strict=True)}
    goal_names = list(GOALS)
    about = note(width=50)
    weights_note_text = "the driver sees these weights, so it drives differently"
    weights_note = Label(weights_note_text, FAINT, size=SMALL)
    half = (len(rewards.TERMS) + 1) // 2
    breakdown = [Label("\n".join(" " * 10 for _ in range(half)), DIM) for _ in range(4)]
    start = Button("Start training", v.toggle_training)
    start.active = True
    where = note(width=50)
    playback, update_playback = playback_row(v)

    def apply(new: dict[str, float]) -> bool:
        try:
            v.env.set_rewards(RewardWeights(**new))
        except SettingsError as e:
            weights_note.text, weights_note.color = str(e)[:70], WARN
            return False
        weights.update(new)
        weights_note.text, weights_note.color = weights_note_text, FAINT
        return True

    def setter(name: str) -> Callable[[float], None]:
        def set_weight(value: float) -> None:
            apply({**weights, name: value})

        return set_weight

    sliders = {
        name: Slider(name, 0.0, hi, weights[name], setter(name), fmt)
        for name, (hi, fmt) in WEIGHT_RANGES.items()
    }

    def matching_goal() -> int:
        for i, (w, _) in enumerate(GOALS.values()):
            if all(abs(weights[k] - getattr(w, k)) < 1e-9 for k in rewards.TERMS):
                return i
        return -1

    def show_weights() -> None:
        for k, slider in sliders.items():
            if slider.value != weights[k]:
                slider.value = weights[k]
                slider.refresh()

    def pick(i: int) -> None:
        w, _ = GOALS[goal_names[i]]
        if apply({k: getattr(w, k) for k in rewards.TERMS}):
            if w.drift > 0:
                v.set_drift(True)
            show_weights()

    goal = Choice(goal_names, matching_goal(), pick)

    def update() -> None:
        update_playback()
        w = v.env.weights
        current = {name: float(x) for name, x in zip(rewards.TERMS, w, strict=True)}
        if current != weights:  # a new env: a driver loaded, or the number of cars changed
            weights.update(current)
            show_weights()
        goal.set(matching_goal())
        if goal.index >= 0:
            about.text = GOALS[goal_names[goal.index]][1]
        elif all(weights[k] == getattr(DEFAULT, k) for k in rewards.TERMS):
            about.text = "no goal picked: it just learns to finish laps"
        else:
            about.text = "your own weights, see the advanced settings"
        part = v.last_terms * w * rewards.SIGNS / np.abs(w).sum()
        values = [f"{value:+.4f}" for value in part]
        for k, column in enumerate(
            (rewards.TERMS[:half], values[:half], rewards.TERMS[half:], values[half:])
        ):
            breakdown[k].text = "\n".join(column)
        if v.training is None:
            caption = "Start training"
        elif v.training.stop_asked:
            caption = "Saving...  click to stop now"
        else:
            caption = "Stop training"
        if start.text != caption:
            start.text = caption
            start.refresh()
        where.text = v.train_status or "it learns here, in its own process"

    advanced = Column(
        *sliders.values(),
        weights_note,
        Heading("Last step, watched car"),
        Row(*breakdown),
    )
    body = Column(
        Heading("What should it learn?"),
        goal,
        about,
        Spacer(),
        start,
        where,
        Cycle("Practise on", TRACK_CHOICES, v.train_tracks_mode, v.set_train_tracks),
        playback,
        Collapsible("Advanced: reward weights", advanced, lambda: v.menu.refresh_panel()),
    )
    return Tab("Teach", body, update, "Teach a new driver", "it learns by trial and error")


def tracks_tab(v: Viewer) -> Tab:
    evaluation = len(v.tracks)
    shown = note(width=44)
    status = note(width=44)
    tool = v.draw_tool

    def stroke_do(action: str) -> Callable[[], None]:
        def run() -> None:
            if tool.stroke is not None:
                getattr(tool.stroke, action)()

        return run

    look = theme_choice(v)
    width = Slider("Road width", *WIDTH_RANGE, tool.width, tool.set_width, "{:.1f} m", 0.1)

    def update() -> None:
        track = v.scene.track
        kind = "loop" if track.closed else "open"
        where = f"{v.track_index + 1} of {len(v.tracks)}"
        shown.text = f"{track.spec.id}: {kind}, {track.length:.0f} m   ({where})"
        look.set(THEMES.index(v.theme.name))
        if width.value != tool.width:  # Shift+wheel changes it too
            width.value = tool.width
            width.refresh()
        status.text = tool.status() or v.draw_status or "hold the left button and draw"

    draw = Button("Draw a new track", v.start_drawing, key="D")
    draw.active = True
    body = Column(
        Heading("On show"),
        shown,
        Row(Button("Next track", v.next_track, key="N"), Button("Random track", v.generate_track)),
        look,
        Label(
            f"the first {min(evaluation, 4)} are test tracks, never practised on", FAINT, size=SMALL
        ),
        Heading("Draw"),
        Row(draw, Button("Continue this one", v.continue_drawing)),
        Row(
            Button("Undo", stroke_do("undo"), key="Ctrl+Z"),
            Button("Redo", stroke_do("redo")),
            Button("Close loop", stroke_do("close"), key="L"),
            Button("Save", v.finish_drawing, key="Enter"),
        ),
        width,
        Label("Shift+wheel changes the width as you draw", FAINT, size=SMALL),
        status,
    )
    return Tab("Tracks", body, update, "Build a track", "pick one, or draw your own")


def theme_choice(v: Viewer) -> Choice:
    names = [name.capitalize() for name in THEMES]
    return Choice(names, THEMES.index(v.theme.name), lambda i: v.set_theme(THEMES[i]))


def view_tab(v: Viewer) -> Tab:
    focus = note(width=24)
    look = theme_choice(v)
    sensors = Toggle("Sensor beams", v.show_sensors, v.set_sensors)
    follow = Toggle("Follow the car", v.camera.following, v.follow)

    def update() -> None:
        sync(follow, v.camera.following)
        sync(sensors, v.show_sensors)
        look.set(THEMES.index(v.theme.name))
        focus.text = f"watching car {v.focus + 1} of {v.scene.n}"

    shown = v.env.n if v.env.n in CAR_COUNTS else CAR_COUNTS[-1]
    body = Column(
        Heading("Cars on the track"),
        Choice(
            [str(n) for n in CAR_COUNTS],
            CAR_COUNTS.index(shown),
            lambda i: v.set_cars(CAR_COUNTS[i]),
        ),
        Row(focus, Button("Next car", v.next_car, key="Tab"), stretch=False),
        Heading("Track look"),
        look,
        Heading("Display"),
        Row(sensors, follow),
        Button("Fit the track in view", v.fit, key="F"),
        Heading("Interface size"),
        Choice(
            [f"{s:.0%}" for s in UI_SCALES],
            UI_SCALES.index(v.ui_setting),
            lambda i: v.set_ui_scale(UI_SCALES[i]),
        ),
    )
    return Tab("View", body, update, "View", right=True)


def tabs(v: Viewer) -> list[Tab]:
    return [watch_tab(v), drive_tab(v), teach_tab(v), tracks_tab(v), view_tab(v)]
