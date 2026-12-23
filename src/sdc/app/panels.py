"""The viewer's menu panels, one per mode. Each reads and changes the viewer it's given."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from sdc.app.menu import Tab
from sdc.app.themes import THEMES
from sdc.app.track_drawing import WIDTH_RANGE
from sdc.app.widgets import (
    DIM,
    FAINT,
    GAP,
    SMALL,
    TEXT,
    TITLE,
    WARN,
    BigButton,
    Button,
    Choice,
    Collapsible,
    Column,
    Heading,
    Label,
    Row,
    Slider,
    Spacer,
    Switch,
    Toggle,
    Widget,
)
from sdc.paths import runs_dir
from sdc.settings import SettingsError
from sdc.simulator import rewards
from sdc.simulator.car_condition import Tuning
from sdc.simulator.rewards import RewardWeights
from sdc.training.library import RunInfo, list_runs

if TYPE_CHECKING:
    from sdc.app.window import Viewer

CAR_COUNTS = (1, 2, 4, 8, 16)
TRACK_CHOICES = ["Random", "Random + mine", "Only mine"]
CAMERAS = ["Whole track", "Follow", "Behind the car"]
SPEEDS = (1, 4, 0)  # 0 = as fast as it goes
SPEED_NAMES = ["1x", "4x", "max"]
UI_SCALES = (0.75, 1.0, 1.25, 1.5, 2.0)
# slider per reward weight: plain name, max, display format
WEIGHT_RANGES = {
    "progress": ("Finish laps", 2.0, "{:.2f}"),
    "speed": ("Go fast", 1.0, "{:.2f}"),
    "time": ("Hurry", 0.2, "{:.3f}"),
    "crash": ("Avoid crashes", 20.0, "{:.1f}"),
    "drift": ("Slide sideways", 2.0, "{:.2f}"),
    "jerk": ("Smooth inputs", 2.0, "{:.2f}"),
    "g_force": ("Gentle corners", 5.0, "{:.2f}"),
}
PULLS = (0.15, 0.0, -0.15)  # steering off-centre: left, none, right
# Goals for a new driver. Race is what experiments/race.json trains with; Smooth
# pays more for gentle controls and low g-forces; Drift pays for sliding the rear.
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


KEYS = [
    ("Arrows", "steer and drive"),
    ("Space", "handbrake"),
    ("P", "pause"),
    ("F", "show the whole track"),
    ("C", "follow the car"),
    ("V", "view from behind the car"),
    ("Tab", "next car"),
    ("N", "next track"),
    ("D", "draw a track"),
    ("1 - 5", "Watch, Drive, Train, Tracks, Car"),
    ("H", "this list"),
    ("Esc", "close a panel, or quit"),
]


def more(v: Viewer, body: Column) -> Collapsible:
    """The folded "More options" row every panel ends with."""
    return Collapsible("More options", body, lambda: v.menu.refresh_panel())


def camera_index(v: Viewer) -> int:
    return 2 if v.camera.chasing else 1 if v.camera.following else 0


def camera_choice(v: Viewer) -> Choice:
    def pick(i: int) -> None:
        if i == 0:
            v.chase(False)
            v.follow(False)
            v.fit()
        elif i == 1:
            v.follow(True)
        else:
            v.chase(True)

    return Choice(CAMERAS, camera_index(v), pick)


def speed_row(v: Viewer) -> tuple[Row, Choice]:
    speed = Choice(SPEED_NAMES, SPEEDS.index(v.speed), lambda i: v.set_speed(SPEEDS[i]))
    return Row(Label("Speed", DIM), speed), speed


def theme_choice(v: Viewer) -> Choice:
    names = [name.capitalize() for name in THEMES]
    return Choice(names, THEMES.index(v.theme.name), lambda i: v.set_theme(THEMES[i]))


def driver_facts(r: RunInfo) -> tuple[str, str]:
    """Two plain lines about a trained driver: how good, and how much practice."""
    try:
        settings = json.loads((r.folder / "settings.json").read_text())
    except (OSError, ValueError):
        settings = {}
    env = settings.get("env", {})
    seconds = settings.get("eval_seconds") or env.get("episode_seconds") or 60.0
    hours = r.transitions / env.get("agent_hz", 20) / 3600
    practice = f"after {hours:,.0f} hours of practice" if hours >= 1 else "after a short practice"
    best = r.best
    if not best:
        return "not tested yet", practice
    return f"{best['laps'] * 60 / seconds:.1f} laps a minute on new tracks", practice


def watch_tab(v: Viewer) -> Tab:
    """Trained drivers on disk: watch one drive live, or replay what its tests drove."""
    runs: list[RunInfo] = list_runs(runs_dir())
    chosen = {"run": 0, "eval": -1}  # eval: index into the run's recorded test drives
    name = Label(" " * 28, TEXT, bold=True, size=TITLE)
    facts = Label("\n".join(" " * 44 for _ in range(2)), DIM)
    status = note(width=44)
    camera = camera_choice(v)
    speed_line, speed = speed_row(v)
    paused = Toggle("Paused", v.paused, v.set_paused)

    def run() -> RunInfo | None:
        return runs[chosen["run"]] if runs else None

    def step_run(by: int) -> Callable[[], None]:
        def go() -> None:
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
            v.library_status = "no recorded drives for this driver"
            return
        chosen["eval"] = (best_index(r) if index is None else index) % len(recorded)
        v.watch_recording(r, recorded[chosen["eval"]])

    def step_eval(by: int) -> Callable[[], None]:
        def go() -> None:
            r = run()
            if r is not None and r.recorded():
                show((chosen["eval"] if chosen["eval"] >= 0 else best_index(r)) + by)

        return go

    def live() -> None:
        r = run()
        if r is not None:
            v.watch_live(r)

    def update() -> None:
        camera.set(camera_index(v))
        speed.set(SPEEDS.index(v.speed))
        sync(paused, v.paused)
        r = run()
        if r is None:
            name.text = "No trained drivers yet"
            facts.text = "train one in Train, then\ncome back here to watch it"
        else:
            name.text = r.name
            facts.text = "\n".join(driver_facts(r))
        if v.library_status:
            status.text = v.library_status
        elif v.playback is not None:
            status.text = "replaying a drive from its training"
        elif v.agent is not None and v.driver_name == (r.name if r else None):
            status.text = "it's driving now"
            if v.env.n > 1:
                status.text = "faded cars are copies of it: click to watch"
        else:
            status.text = ""
        watch.set_text("Back to live driving" if v.playback is not None else "Watch it drive")

    watch = BigButton("Watch it drive", live)
    card: list[Widget] = [name]
    if len(runs) > 1:
        back, on = Button("", step_run(-1), icon="left"), Button("", step_run(1), icon="right")
        card = [Row(name, back, on, stretch=False)]
    body = Column(
        *card,
        facts,
        Spacer(),
        watch,
        status,
        speed_line,
        camera,
        more(
            v,
            Column(
                Label("Drives it made while it trained", DIM),
                Row(Button("Replay the best", show), Button("Back to live", v.stop_playback)),
                Row(
                    Button("Earlier", step_eval(-1), icon="left"),
                    Button("Later", step_eval(1), icon="right"),
                ),
                paused,
            ),
        ),
    )
    return Tab(
        "Watch",
        body,
        update,
        "Watch a trained driver",
        "a car that taught itself to race",
        icon="watch",
    )


def drive_tab(v: Viewer) -> Tab:
    status = note(width=40)
    start = BigButton("Start driving", lambda: v.set_human(not v.human))
    camera = camera_choice(v)
    recording = Toggle("Record my drive", False, v.set_recording)
    st = v.steering

    def set_sensitivity(value: float) -> None:
        st.sensitivity = value

    def set_steer_speed(value: float) -> None:
        st.speed = value

    def update() -> None:
        start.set_text("Stop driving" if v.human else "Start driving")
        camera.set(camera_index(v))
        sync(recording, v.recorder is not None)
        if v.recorder is not None:
            status.text = f"recording: {len(v.recorder)} steps"
        else:
            status.text = v.demo_status or "a new driver can learn from your recording"

    body = Column(
        start,
        Label("Arrows to steer and drive, Space for the handbrake", DIM),
        camera,
        more(
            v,
            Column(
                Slider(
                    "How far it steers", 0.2, 1.0, st.sensitivity, set_sensitivity, "{:.0%}", 0.05
                ),
                Slider("How fast it steers", 0.5, 6.0, st.speed, set_steer_speed, "{:.1f}", 0.5),
                recording,
                status,
            ),
        ),
    )
    return Tab("Drive", body, update, "Drive yourself", "you drive the first car", icon="drive")


def train_tab(v: Viewer) -> Tab:
    weights = {name: float(w) for name, w in zip(rewards.TERMS, v.env.weights, strict=True)}
    goal_names = list(GOALS)
    about = note(width=46)
    weights_note_text = "how much each one counts while it learns"
    weights_note = Label(weights_note_text, FAINT, size=SMALL)
    start = BigButton("Start training", v.toggle_training)
    progress = Label("\n".join(" " * 46 for _ in range(2)), DIM)
    speed_line, speed = speed_row(v)
    paused = Toggle("Paused", v.paused, v.set_paused)
    began = {"at": 0.0}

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
        name: Slider(label, 0.0, hi, weights[name], setter(name), fmt)
        for name, (label, hi, fmt) in WEIGHT_RANGES.items()
    }

    def show_weights() -> None:
        for k, slider in sliders.items():
            if slider.value != weights[k]:
                slider.value = weights[k]
                slider.refresh()

    def matching_goal() -> int:
        for i, (w, _) in enumerate(GOALS.values()):
            if all(abs(weights[k] - getattr(w, k)) < 1e-9 for k in rewards.TERMS):
                return i
        return -1

    def pick(i: int) -> None:
        w, _ = GOALS[goal_names[i]]
        if apply({k: getattr(w, k) for k in rewards.TERMS}):
            if w.drift > 0:
                v.set_drift(True)
            show_weights()

    goal = Choice(goal_names, matching_goal(), pick)
    if v.agent is None and goal.index < 0:  # nobody's driving with these weights yet: start on Race
        goal.set(0)
        pick(0)

    def update() -> None:
        w = v.env.weights
        current = {name: float(x) for name, x in zip(rewards.TERMS, w, strict=True)}
        if current != weights:  # a new env: a driver loaded, or the number of cars changed
            weights.update(current)
            show_weights()
        goal.set(matching_goal())
        speed.set(SPEEDS.index(v.speed))
        sync(paused, v.paused)
        if goal.index >= 0:
            about.text = GOALS[goal_names[goal.index]][1]
        elif all(weights[k] == getattr(DEFAULT, k) for k in rewards.TERMS):
            about.text = "pick a goal, or it just learns to finish laps"
        else:
            about.text = "your own mix, see More options"
        training = v.training
        if training is None:
            began["at"] = 0.0
            start.set_text("Start training")
            progress.text = v.train_status or "it practises on random tracks as you watch"
            return
        began["at"] = began["at"] or time.monotonic()
        minutes, seconds = divmod(int(time.monotonic() - began["at"]), 60)
        best = v.stats.get("best")
        tested = f"best so far: {best:.1f} laps on a test track" if best else "not tested yet"
        progress.text = f"training for {minutes} min {seconds:02d} s\n{tested}"
        start.set_text("Saving...  click to stop now" if training.stop_asked else "Stop training")

    weights_body = Column(*sliders.values(), weights_note)
    tracks = Choice(TRACK_CHOICES, v.train_tracks_mode, v.set_train_tracks)
    body = Column(
        Label("What should it learn?", DIM),
        goal,
        about,
        Spacer(),
        start,
        progress,
        more(
            v,
            Column(
                Label("Tracks to practise on", DIM),
                tracks,
                Row(paused, speed_line),
                Heading("Fine-tune the goal"),
                weights_body,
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
    )


def car_tab(v: Viewer) -> Tab:
    """Change the car under the driver while it drives."""
    t = v.tuning
    drift = Toggle("Slippery tyres (drifting)", v.env.settings.drift, v.set_drift)
    pull = Choice(["Left", "Straight", "Right"], PULLS.index(t.pull), lambda i: tune(pull=PULLS[i]))
    hint = note(width=44)

    def tune(**change: float) -> None:
        v.set_tuning(Tuning(**{**v.tuning.__dict__, **change}))

    grip = Slider("Tyre grip", 0.4, 1.5, t.grip, lambda x: tune(grip=x), "{:.0%}", 0.05)
    brakes = Slider("Brakes", 0.1, 1.5, t.brakes, lambda x: tune(brakes=x), "{:.0%}", 0.05)
    power = Slider("Motor power", 0.5, 1.5, t.power, lambda x: tune(power=x), "{:.0%}", 0.05)

    def reset() -> None:
        v.set_tuning(Tuning())
        for slider in (grip, brakes, power):
            slider.value = 1.0
            slider.refresh()
        pull.set(1)

    def update() -> None:
        sync(drift, v.env.settings.drift)
        if v.training is not None:
            hint.text = "changes the cars here, not the ones training"
        elif not v.env.settings.drift and v.tuning.grip != 1:
            hint.text = "grip only matters with slippery tyres on"
        elif v.tuning != Tuning():
            hint.text = "the driver never trained on this car"
        else:
            hint.text = "the car it trained on"

    body = Column(
        grip,
        brakes,
        power,
        Label("Steering pulls to the", DIM),
        pull,
        drift,
        hint,
        Button("Back to normal", reset),
    )
    return Tab("Car", body, update, "Change the car", "while it drives: does it cope?", icon="car")


def tracks_tab(v: Viewer) -> Tab:
    shown = note(width=40)
    status = note(width=44)
    tool = v.draw_tool
    look = theme_choice(v)

    def stroke_do(action: str) -> Callable[[], None]:
        def run() -> None:
            if tool.stroke is not None:
                getattr(tool.stroke, action)()

        return run

    width = Slider("Road width", *WIDTH_RANGE, tool.width, tool.set_width, "{:.1f} m", 0.1)
    obstacles = Choice(["None", "Cones and tyres", "People"], obstacle_index(v), v.set_obstacles)
    obstacle_note = note(width=44)
    save = BigButton("Save track", v.finish_drawing)
    normal = Column(
        shown,
        Row(Button("Next track", v.next_track), Button("New random track", v.generate_track)),
        BigButton("Draw my own", v.start_drawing),
        Label("Look", DIM),
        look,
        Label("On the road", DIM),
        obstacles,
        obstacle_note,
        more(v, Column(Button("Carry on drawing this track", v.continue_drawing))),
    )
    drawing = Column(
        status,
        save,
        Row(Button("Undo", stroke_do("undo")), Button("Redo", stroke_do("redo"))),
        Row(Button("Close the loop", stroke_do("close")), Button("Cancel", v.cancel_drawing)),
        width,
        Label("Enter saves, Esc cancels, Ctrl+Z undoes", FAINT, size=SMALL),
    )
    switch = Switch(normal, drawing)

    def update() -> None:
        panel = v.menu.panels[v.menu.index("Tracks")]
        panel.title.text = "Drawing a track" if tool.active else "Tracks"
        if panel.subtitle is not None:
            panel.subtitle.text = (
                "let go near the start to close it" if tool.active else "pick one, or draw your own"
            )
        if switch.show(1 if tool.active else 0):
            v.menu.refresh_panel()
        track = v.scene.track
        kind = "loop" if track.closed else "open track"
        shown.text = f"track {v.track_index + 1} of {len(v.tracks)}: a {track.length:.0f} m {kind}"
        if v.draw_status.startswith("saved"):
            shown.text = v.draw_status
        look.set(THEMES.index(v.theme.name))
        obstacles.set(obstacle_index(v))
        if obstacles.index == 0:
            obstacle_note.text = ""
        elif v.agent is not None:
            obstacle_note.text = "it never trained with these: expect crashes"
        else:
            obstacle_note.text = "new ones are laid out every few seconds"
        stroke = tool.stroke
        ready = stroke is not None and stroke.closed
        save.set_text("Save track" if ready or stroke is None else "Save track (open ends)")
        if width.value != tool.width:  # Shift+wheel changes it too
            width.value = tool.width
            width.refresh()
        status.text = tool.status() or v.draw_status or "hold the left mouse button and draw"

    return Tab(
        "Tracks", Column(switch), update, "Tracks", "pick one, or draw your own", icon="tracks"
    )


def obstacle_index(v: Viewer) -> int:
    o = v.env.settings.obstacles
    if o.per_10m == 0:
        return 0
    return 2 if o.speed[1] > 0 else 1


def settings_tab(v: Viewer) -> Tab:
    look = theme_choice(v)
    sensors = Toggle("Show what the car senses", v.show_sensors, v.set_sensors)
    shown = v.env.n if v.env.n in CAR_COUNTS else CAR_COUNTS[-1]
    cars = Choice(
        [str(n) for n in CAR_COUNTS], CAR_COUNTS.index(shown), lambda i: v.set_cars(CAR_COUNTS[i])
    )

    def update() -> None:
        sync(sensors, v.show_sensors)
        look.set(THEMES.index(v.theme.name))
        if v.env.n in CAR_COUNTS:
            cars.set(CAR_COUNTS.index(v.env.n))

    body = Column(
        Label("Cars on the track", DIM),
        cars,
        Label("extra cars are faded copies of the same\ndriver; they can't hit each other", DIM),
        Label("Track look", DIM),
        look,
        sensors,
        Label("Text size", DIM),
        Choice(
            [f"{s:.0%}" for s in UI_SCALES],
            UI_SCALES.index(v.ui_setting),
            lambda i: v.set_ui_scale(UI_SCALES[i]),
        ),
    )
    return Tab("Settings", body, update, right=True, icon="settings", icon_only=True)


def help_tab(v: Viewer) -> Tab:
    keys = Label("\n".join(k for k, _ in KEYS), TEXT, bold=True)
    what = Label("\n".join(w for _, w in KEYS), DIM)
    body = Column(Row(keys, what, gap=2 * GAP, stretch=False))
    return Tab("Help", body, title="Keyboard", right=True, icon="help", icon_only=True)


def tabs(v: Viewer) -> list[Tab]:
    return [
        watch_tab(v),
        drive_tab(v),
        train_tab(v),
        tracks_tab(v),
        car_tab(v),
        settings_tab(v),
        help_tab(v),
    ]
