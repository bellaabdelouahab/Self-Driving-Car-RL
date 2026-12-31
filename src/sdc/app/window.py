"""The app's window: what is on show, and what the menus and keys do.

The user picks a driver, a car and a track, and then watches, drives or trains. The cars on
show come from one of three places:
- `env`, the world in this window, driven by the picked driver or by the keyboard
- `playback`, a recorded drive
- `training`, a driver learning in its own process

Drawing is in world_view.py, the menus are in panels/, keys and mouse in clicks.py.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyglet
from PIL import Image
from pyglet.math import Mat4

from sdc.app.camera import Camera
from sdc.app.clicks import CameraControls, InputRouter, Shortcuts
from sdc.app.draw_tool import DrawTool
from sdc.app.hud import HudBar, LapTimer, StatsCard, hud_info
from sdc.app.keyboard import Keys, Presses, Steering, gas_room, gentle, steering_room
from sdc.app.live_training import STOP_WAIT, LocalTraining
from sdc.app.loading import DriverLoader
from sdc.app.menu import BottomMenu
from sdc.app.panels import GOALS, all_tabs, controls, goal_name
from sdc.app.panels.train import TRAIN_STEPS
from sdc.app.playback import Playback
from sdc.app.scene import Scene, Timeline
from sdc.app.smooth_edges import SmoothEdges
from sdc.app.themes import DEFAULT, get_theme
from sdc.app.track_drawing import Stroke
from sdc.app.welcome import Welcome
from sdc.app.widgets import PAD
from sdc.app.world_view import WorldView, metres_to_pixels
from sdc.paths import ensure_dir, runs_dir, tracks_dir
from sdc.settings import SettingsError
from sdc.simulator import rewards
from sdc.simulator.car_condition import Tuning
from sdc.simulator.env import BatchedEnv
from sdc.simulator.obstacles import ObstacleSettings
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.rewards import RewardWeights
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track
from sdc.training.demos import DemoRecorder
from sdc.training.library import (
    RunInfo,
    SavedTraining,
    list_runs,
    read_run,
    rename_run,
    saved_trainings,
)

if TYPE_CHECKING:  # TensorFlow takes seconds to load; driving and drawing don't need it
    from sdc.drivers.base import Agent
    from sdc.training.settings import TrainSettings

FOLLOW_ZOOM = 4.0  # zoom used when following starts from further out
CHASE_VIEW = 15.0  # metres of track the window's height shows when the chase view starts
NO_LIMIT = 1e6  # seconds
GOOD_TYRES = 1.1  # friction of the tyres on the car you drive
UNNAMED = "trained-"  # what a training is called, with the date, until it gets a name
SURE = 1.5  # seconds before another click on Stop can throw the last minutes away
TEST_EVERY = 20_000  # steps; often, to see it get better
SETTLED = 0.4  # seconds after a slider moved that its new value goes to the training
GAMMA = 0.995  # of the drivers trained here; theirs is in a file that loads TensorFlow
RANDOM_TRACKS = 32  # how many a training makes for itself
MOST_OWED = 3  # steps to catch up on; a computer that is slower than that runs slower
MAX_STEP_TIME = 0.012  # seconds of stepping per tick at "max" speed, so the window stays smooth

# what the Track panel can put on the road
OBSTACLE_KINDS = (
    ObstacleSettings(),
    ObstacleSettings(per_10m=0.5),
    # the car is a 1:5 model, so people are too: 0.5 m wide shoulders, walking 1 to 1.7 m/s
    ObstacleSettings(per_10m=0.6, speed=(0.2, 0.35), radius=(0.05, 0.07), crossing=True),
)


class Window(pyglet.window.Window):
    def __init__(
        self,
        env: BatchedEnv,
        agent: Agent | None,
        tracks: list[Track],
        human: bool = False,
        train_settings: TrainSettings | None = None,
        welcome: bool = False,
        theme: str = DEFAULT,
    ) -> None:
        super().__init__(1280, 860, "Self-driving cars", resizable=True)
        self.smooth_edges = SmoothEdges()
        self.env, self.agent, self.tracks, self.human = env, agent, tracks, human
        # what the user picked
        self.driver_name = ""  # the run whose driver is at the wheel
        self.track_index = 0
        self.tuning = Tuning()  # the Car panel's changes, kept when the env is rebuilt
        self.speed = 1  # steps per tick, or times real time in training; 0 = flat out
        self.paused = False
        self.focus = 0  # the car we watch
        self.together = True  # the cars here start from one place, not spread over the track
        self.ui_setting = 1.0
        # training a new driver
        self.train_settings = train_settings
        self.goal: RewardWeights = GOALS["Race"][0]
        self.goal_sent = self.goal  # what the training is rewarded for now
        self.goal_changed = 0.0
        self.test_every = train_settings.eval_every if train_settings else TEST_EVERY
        self.train_tracks = "Random"  # see _practice_tracks
        self.practice_track: Track | None = None  # where the training is, also during an exam
        self.new_track = "exam"  # when practice moves to another one, see TrainSettings
        self.train_together = False
        self.train_slides = False  # do the tyres of the cars training slide?
        self.train_cars = train_settings.env.cars if train_settings else 16
        self.train_steps = train_settings.transitions if train_settings else 1_000_000
        self.saved = saved_trainings(runs_dir())
        self.unnamed: Path | None = None  # a training that has just been saved
        self.new_name = ""  # and the name it gets once it has loaded
        self.go_on_with: SavedTraining | None = None  # None: train a new driver
        self.train_shown: int | None = None  # how many of those to draw; None: all
        self.training: LocalTraining | None = None
        # other places cars can come from
        self.playback: Playback | None = None
        self.loader = DriverLoader()
        self.recorder: DemoRecorder | None = None
        # one line per panel about how the last thing went
        self.driver_status = self.drive_status = self.train_status = self.track_status = ""

        self.keys = pyglet.window.key.KeyStateHandler()
        self.push_handlers(self.keys)
        self.steering, self.presses = Steering(), Presses()
        self.drawn_at = 0.0
        self.owed = 0.0  # seconds that have passed and still have to be driven
        self.sim_time = 0.0  # seconds driven here, for lap times
        self.lap_timer = LapTimer()
        self.camera = Camera(self.width, self.height)
        self.world = WorldView(env.car, get_theme(theme))
        self.scene: Scene
        self.timeline: Timeline
        self._start_here()

        self.draw_tool = DrawTool(self)
        self.menu = BottomMenu(all_tabs(self), controls(self))
        self.menu.pinned = lambda: self.draw_tool.active  # the track tools stay while drawing
        self.hud = HudBar()
        self.train_card = StatsCard("Training", 10)
        self.ui_batch = pyglet.graphics.Batch()
        self.top_batch = pyglet.graphics.Batch()  # the welcome screen, over everything
        self.welcome = Welcome(
            [
                ("Watch the AI drive", "a car that taught\nitself to race", self.watch),
                ("Drive yourself", "arrow keys and Space", self.drive),
                ("Train a new driver", "pick a goal, watch\nit learn", self.train),
                ("Build a track", "draw one, or get\na random one", self.build_track),
            ],
            on_close=self._layout_ui,
        )
        self.welcome.visible = welcome
        self.hand_cursor = False
        self.router = InputRouter(
            self.welcome, self.menu, self.draw_tool, CameraControls(self), Shortcuts(self)
        )
        self._layout_ui(rebuild=True)
        pyglet.clock.schedule_interval(self.run_steps, 1 / 120)
        pyglet.clock.schedule_interval(self.read_keys, 1 / 60)

    # --- what the user can do: the welcome screen, and Watch, Drive and Train in the menu ---

    def watch(self) -> None:
        """Let the picked driver drive, or the first in the list if none is picked yet."""
        self.set_human(False)
        self.menu.show("Watch")
        if self.agent is None and self.playback is None and not self.loader.name:
            ready = [r for r in list_runs(runs_dir()) if r.has_driver]
            if ready:
                run = next((r for r in ready if r.name == "racer"), ready[0])
                recorded = run.best_recording()
                if recorded is not None:  # something to see while it loads
                    self.watch_recording(run, recorded)
                self.pick_driver(run)

    def drive(self) -> None:
        self.set_human(True)
        if self.human:
            self.menu.close()  # it would cover the car
        else:
            self.menu.show("Drive")  # says why not

    def train(self) -> None:
        self.menu.show("Train")

    def build_track(self) -> None:
        self.menu.show("Track")

    # --- the driver ---

    def pick_driver(self, run: RunInfo) -> None:
        """Put a trained driver at the wheel, in the car it learned with."""
        if self.training is not None:
            self.driver_status = "stop training to change the driver"
        elif not run.has_driver:
            self.driver_status = f"{run.name} has no saved driver yet"
        elif not self.loader.name:
            self.driver_status = f"loading {run.name}..."
            self.loader.start(run, self.tracks[self.track_index], self.env.n)

    def _take_driver(self) -> None:
        """Swap the driver in once it has loaded."""
        loaded = self.loader.take()
        if loaded is None or self.training is not None:
            return
        if isinstance(loaded, str):
            self.driver_status = loaded
            return
        self.set_recording(False)
        self.playback, self.human, self.driver_status = None, False, ""
        self.agent, self.driver_name, self.env = loaded.agent, loaded.name, loaded.env
        self.world.use_car(self.env.car)
        self._start_here()

    def watch_recording(self, run: RunInfo, transitions: int) -> None:
        """Replay what `run` drove in its exam at `transitions`."""
        if self.training is not None:
            self.driver_status = "stop training to watch a replay"
            return
        try:
            self.playback = Playback(run, transitions)
        except (OSError, ValueError, KeyError) as e:
            self.driver_status = f"can't read that replay: {e}"[:70]
            return
        self.set_recording(False)
        self.human, self.driver_status, self.focus = False, "", 0
        self._show(self.playback.scene())

    def stop_playback(self) -> None:
        if self.playback is not None:
            self.playback = None
            self._show(Scene.from_env(self.env, np.zeros(self.env.n)))

    # --- the car ---

    def set_tuning(self, tuning: Tuning) -> None:
        self.tuning = tuning
        self.env.tune(tuning)
        self.steering.top_speed = min(self.steering.top_speed, self.top_speed / 3.6)
        if self.training is not None:
            self.training.change_car(tuning, self.train_slides)

    @property
    def top_speed(self) -> float:
        """What the motor can do, km/h."""
        return self.tuning.top_speed * self.env.params.max_speed * 3.6

    def set_top_speed(self, kmh: float) -> None:
        """For every car: yours, and the ones training too."""
        factor = kmh / 3.6 / self.env.params.max_speed
        self.set_tuning(replace(self.tuning, top_speed=factor))
        self.steering.top_speed = kmh / 3.6

    def set_your_top_speed(self, kmh: float) -> None:
        """For you alone, but the car has to be able to."""
        self.steering.top_speed = kmh / 3.6
        if kmh > self.top_speed:
            self.set_top_speed(kmh)

    @property
    def slides(self) -> bool:
        return self.env.settings.drift if self.training is None else self.train_slides

    def set_drift(self, on: bool) -> None:
        """Tyres that slide, and a handbrake that locks the rear."""
        if self.training is not None:
            self.train_slides = on
            self.training.change_car(self.tuning, on)
            return
        self.env.settings = self.env.settings.replace(drift=on)
        self.env.car_drift[:] = on

    def set_cars(self, n: int) -> None:
        """How many copies share the track here. Training uses its own number."""
        if self.training is None and n != self.env.n:
            self._rebuild_env(cars=n)

    def set_together(self, on: bool) -> None:
        self.together = on
        if self.training is None:
            self.stop_playback()
            self._start_here()

    # --- the track ---

    def next_track(self) -> None:
        if self.playback is not None:
            self.playback.next_track()
            self._show(self.playback.scene())
        else:
            self.pick_track((self.track_index + 1) % len(self.tracks))

    def pick_track(self, index: int) -> None:
        """Drive on another track, or while training: practise on that one from now on."""
        self.track_status = ""
        if self.training is not None:
            self.track_index = index
            self.practise_on("This one")
            return
        self.stop_playback()
        self.show_track(index)

    def show_track(self, index: int) -> None:
        if self.training is not None or self.playback is not None or self.draw_tool.active:
            return  # the trainer picks its tracks
        self.track_index = index
        self._start_here()

    def generate_track(self) -> None:
        seed = int(time.time() * 1000) % 1_000_000
        self.tracks.append(TrackPool(1, seed=seed).tracks[0])
        self.pick_track(len(self.tracks) - 1)

    def set_theme(self, name: str) -> None:
        self.world.theme = get_theme(name)
        self._show_track()

    def set_obstacles(self, kind: int) -> None:
        """0: a clear track, 1: cones, tyres and the like standing on it, 2: people walking."""
        if self.training is None:
            self._rebuild_env(obstacles=OBSTACLE_KINDS[kind])

    def start_drawing(self, stroke: Stroke | None = None) -> None:
        self.stop_playback()
        self.camera.following = False
        self.draw_tool.start(stroke)
        self.track_status = ""
        self.menu.show("Track")  # its drawing tools: undo, close the loop, save

    def continue_drawing(self) -> None:
        """Carry on from the end of the track on show, if it's open."""
        try:
            stroke = Stroke.continue_from(self.scene.track.spec)
        except ValueError as e:
            self.track_status = str(e)
            return
        self.start_drawing(stroke)

    def cancel_drawing(self) -> None:
        self.draw_tool.stop()
        self.track_status = "drawing dropped"

    def finish_drawing(self) -> None:
        """Save the drawing as a track and put the cars on it."""
        stroke = self.draw_tool.stroke
        if stroke is None:
            return
        name = time.strftime("drawn-%Y%m%d-%H%M%S")
        try:
            spec = stroke.to_spec(name)
            track = Track(spec)
        except (ValueError, SettingsError) as e:
            self.track_status = f"can't use it yet: {e}"[:70]
            return
        spec.save(ensure_dir(tracks_dir()) / f"{name}.track.json")
        self.draw_tool.stop()
        self.tracks.append(track)
        self.pick_track(len(self.tracks) - 1)
        kind = "loop" if spec.closed else "open track"
        self.track_status = f"saved {kind} {name}, {track.length:.0f} m"

    # --- watching and driving ---

    def set_human(self, on: bool) -> None:
        """You drive car 1 with the arrow keys."""
        if on and self.training is not None:
            self.drive_status = "stop training to drive"
            return
        self.human = on
        if on:
            self.stop_playback()
            self.focus = 0
            self.chase(True)
            # no reset for standing still
            self.env.settings = self.env.settings.replace(stall_seconds=NO_LIMIT)
        else:
            self.set_recording(False)
        self._prepare_your_car()

    def set_good_car(self, on: bool) -> None:
        self.steering.good_car = on
        self._prepare_your_car()

    def _prepare_your_car(self) -> None:
        """Good tyres and no faults for the car you drive, unless you want the AI's."""
        easy = self.human and self.steering.good_car
        condition = self.env.condition
        if easy or condition.looked_after[0]:
            condition.look_after(0, easy, max(GOOD_TYRES / self.env.params.mu, 1.0), self.env.rng)

    def set_recording(self, on: bool) -> None:
        """Record your drive; turning it off saves it to the demos folder."""
        if on:
            self.set_human(True)
            self.recorder = DemoRecorder()
        elif self.recorder is not None:
            recorder, self.recorder = self.recorder, None
            self.drive_status = "nothing recorded"
            if len(recorder):
                self.drive_status = f"saved {len(recorder)} steps as {recorder.save().stem}"

    def set_paused(self, on: bool) -> None:
        self.paused = on
        if self.training is not None:
            self.training.pause(on)

    def set_speed(self, speed: int) -> None:
        self.speed = speed
        if self.training is not None:
            self.training.set_speed(speed)

    def next_car(self) -> None:
        self.focus = (self.focus + 1) % self.scene.n

    def pick_car(self, x: float, y: float) -> bool:
        """Watch the car under the cursor, if there is one."""
        sc = self.shown()
        if sc.n < 2 or self.draw_tool.active:
            return False
        on_screen = self.camera.to_screen(np.column_stack([sc.x, sc.y]))
        d = np.hypot(*(on_screen - (x, y)).T)
        k = int(np.argmin(d))
        if d[k] > max(20.0, self.env.params.length * self.camera.scale):
            return False
        self.focus = k
        return True

    # --- training ---

    def toggle_training(self) -> None:
        """Start, or stop: the first click ends with an exam, the second one skips that and the
        third doesn't wait for it to save."""
        if self.training is None:
            self._start_training()
        elif not self.training.stop_asked:
            self.training.finish()
        elif not self.training.saving_since:
            self.training.stop()
        elif time.monotonic() - self.training.saving_since > SURE:
            self.training.kill()
            name = self.training.folder.name
            self.training.ended = f"{name}: stopped without saving the last minutes"

    def choose_training(self, saved: SavedTraining | None) -> None:
        """What Start does: go on with a saved training, or begin a new one."""
        self.go_on_with, self.train_status = saved, ""
        if saved is not None:
            goal = saved.settings["transitions"]
            longer = [n for n in TRAIN_STEPS if n > saved.steps]
            self.train_steps = goal if goal > saved.steps else longer[0]
            self.goal = RewardWeights.from_dict(saved.settings["env"]["rewards"])
            self.test_every = saved.settings["eval_every"]

    def _continue_training(self, saved: SavedTraining) -> None:
        """With its own cars and tracks, and the car it was learning to drive."""
        if self.train_steps <= saved.steps:
            self.train_status = f"it has done {saved.steps:,} steps: train for longer"
            return
        self.set_human(False)
        self.stop_playback()
        self.set_tuning(Tuning(**saved.tuning))
        s = saved.settings
        self.train_slides, self.new_track = s["env"]["drift"], s.get("new_track", "exam")
        self.train_tracks = "Both" if s["track_files"] else "Random"
        if s["train_tracks"] == 0:
            self.train_tracks = "Mine"
            if len(s["track_files"]) == 1:
                self.train_tracks = "This one"
        changes = {"transitions": self.train_steps}
        training = LocalTraining(saved.folder, None, self.speed, changes)
        if self.test_every != s["eval_every"]:
            training.test_every(self.test_every)
        self.goal_sent = RewardWeights.from_dict(s["env"]["rewards"])
        self._follow_new_training(training)

    def _start_training(self) -> None:
        if self.go_on_with is not None:
            self._continue_training(self.go_on_with)
            return
        goal: dict[str, Any] = {"rewards": self.goal, "cars": self.train_cars}
        if self.goal.drift:
            goal["drift"] = True
        if self.train_together:
            goal |= {"random_start": False, "both_directions": False}
        changes: dict[str, Any] = {
            "env": goal,
            "transitions": self.train_steps,
            "eval_every": self.test_every,
        }
        if self.train_settings is None:
            changes["best_by"] = "return"  # the best at its goal, not the most laps
        folder = runs_dir() / time.strftime(f"{UNNAMED}%Y%m%d-%H%M%S")
        tracks = self._practice_tracks(folder)
        if tracks is None:
            self.train_status = "no saved tracks yet: draw one in Track"
            return
        changes |= tracks
        self.set_human(False)
        self.stop_playback()
        training = LocalTraining(folder, self.train_settings, self.speed, changes)
        base = self.train_settings.env if self.train_settings else EnvSettings()
        self.train_slides = bool(self.goal.drift) or base.drift
        training.change_car(self.tuning, self.train_slides)
        self.goal_sent = self.goal
        self._follow_new_training(training)

    def _follow_new_training(self, training: LocalTraining) -> None:
        self.training, self.unnamed, self.practice_track = training, None, None
        training.pause(self.paused)
        training.wants = goal_name(self.goal_sent)
        self.train_status = ""
        self._layout_ui()  # the bar at the top makes room for the card
        self.train_card.build(self.ui_batch, None)

    def _practice_tracks(self, folder: Path) -> dict[str, Any] | None:
        """The settings for the tracks picked in Train; None if there are none of yours."""
        base = self.train_settings
        own: dict[str, Any] = {
            "train_tracks": (base.train_tracks if base else 0) or RANDOM_TRACKS,
            "track_files": base.track_files if base else (),
            "new_track": self.new_track,
        }
        if self.train_tracks == "Random":
            return own
        if self.train_tracks == "This one":
            path = ensure_dir(folder) / "practice.track.json"
            self.tracks[self.track_index].spec.save(path)
            return {"train_tracks": 0, "track_files": (str(path),)}
        names = tuple(p.name.removesuffix(".track.json") for p in saved_track_files())
        if not names:
            return None
        own["track_files"] = names
        return own | ({"train_tracks": 0} if self.train_tracks == "Mine" else {})

    def practise_on(self, tracks: str, new_track: str | None = None) -> None:
        """What to train on, also for a training that has already started."""
        self.train_tracks, self.new_track = tracks, new_track or self.new_track
        self.train_status = ""
        if self.training is None:
            return
        changes = self._practice_tracks(self.training.folder)
        if changes is None:
            self.train_status = "no saved tracks yet: draw one in Track"
            return
        self.training.practise_on(changes)
        self.track_status = "moving the cars there" + (" once you unpause" * self.paused)

    def practise_elsewhere(self) -> None:
        """Another track, right now."""
        if self.training is None:
            return
        if self.train_tracks == "This one":  # it knows no other
            self.generate_track()
        else:
            self.training.next_track()

    def test_now(self) -> None:
        if self.training is not None and self.training.phase != "test drive":
            self.training.test_now()

    def set_test_every(self, steps: int) -> None:
        self.test_every = steps
        if self.training is not None:
            self.training.test_every(steps)

    def set_goal(self, goal: RewardWeights) -> None:
        """What a driver is rewarded for, also one that is training. Making crashes cost more
        can raise the cost of time with it, or a driver learns that parking is cheaper."""
        gamma = self._gamma()
        try:
            goal.check_discount(gamma)
        except SettingsError:
            goal = replace(goal, time=goal.crash * (1 - gamma))
        self.goal, self.goal_changed = goal, time.monotonic()

    def _gamma(self) -> float:
        if self.go_on_with is not None:
            s = self.go_on_with.settings
            return float(s["sac" if s["algorithm"] == "sac" else "agent"]["gamma"])
        return self.train_settings.learner.gamma if self.train_settings else GAMMA

    def _send_goal(self, training: LocalTraining) -> None:
        if self.goal == self.goal_sent or time.monotonic() - self.goal_changed < SETTLED:
            return
        if self.goal.drift and not self.train_slides:
            self.set_drift(True)
        self.goal_sent = self.goal
        training.reward(self.goal, goal_name(self.goal))

    def set_train_steps(self, steps: int) -> None:
        self.train_steps = steps
        if self.training is not None:
            self.training.train_for(steps)

    def name_training(self, name: str) -> None:
        """Name the training that was just saved; without a name it keeps its date."""
        folder, self.train_status = self.unnamed, ""
        if folder is None or not name.strip():
            self.unnamed = None
            return
        if self.loader.name:  # Windows can't rename a folder that is being read
            self.new_name, self.train_status = name, "one moment, still loading it"
            return
        self.new_name = ""
        try:
            new = rename_run(folder, name)
        except (OSError, SettingsError) as e:
            self.train_status = str(e)[:60]
            return
        self.unnamed = None
        if self.driver_name == folder.name:
            self.driver_name = new.name
        chosen = self.go_on_with is not None and self.go_on_with.folder == folder
        self.saved = saved_trainings(runs_dir())
        if chosen:
            self.choose_training(next(s for s in self.saved if s.folder == new))
        self.train_status = f"saved as {new.name}"

    def keep_this_track(self) -> None:
        """Practise only on the track the training is on now, and add it to yours."""
        ids = [t.spec.id for t in self.tracks]
        track = self.practice_track or self.scene.track
        if track.spec.id not in ids:
            self.tracks.append(track)
            ids.append(track.spec.id)
        self.pick_track(ids.index(track.spec.id))

    def _follow_training(self) -> None:
        assert self.training is not None
        before = self.scene
        self._send_goal(self.training)
        for kind, data in self.training.read():
            if kind == "start":
                self.scene = replace(self.scene, angles=data["angles"], mount=data["mount"])
            elif kind == "track":
                self.scene = replace(self.scene, track=Track(data["spec"]))
                if not data["testing"]:
                    self.practice_track = self.scene.track
                self._show_track()
                self.track_status = ""
                if not self.draw_tool.active:
                    self.fit()
            elif kind == "frame":
                cars = ("x", "y", "yaw", "vx", "scan", "laps")
                frame = {name: data[name][: self.train_shown] for name in cars}
                self.scene = self.scene.moved(frame)
        if self.scene is not before:
            now = time.perf_counter()
            self.timeline.add(self.scene, now - self.owed, now)
        if not self.training.alive:
            self._end_training(self.training)

    def _end_training(self, training: LocalTraining) -> None:
        self.training = None
        self.train_card.delete()
        self.track_status = ""
        self.saved = saved_trainings(runs_dir())
        stopped = [s for s in self.saved if s.folder == training.folder and training.stop_asked]
        self.choose_training(stopped[0] if stopped else None)
        self.train_status = training.ended
        self._layout_ui()
        self._start_here()
        if (training.folder / "checkpoint").exists() and training.folder.name.startswith(UNNAMED):
            self.unnamed = training.folder  # the Train panel asks for a name
            self.menu.show("Train")
        if (training.folder / "best.keras").exists():  # let the new driver show what it can do
            self.pick_driver(read_run(training.folder))

    # --- the world in this window ---

    def _rebuild_env(self, **change: Any) -> None:
        old = self.env
        self.env = BatchedEnv(old.car, old.track, old.settings.replace(**change))
        weights = map(float, old.weights)
        self.env.set_rewards(RewardWeights(**dict(zip(rewards.TERMS, weights, strict=True))))
        self._start_here()

    def _start_here(self) -> None:
        """Put this window's cars at the start of the picked track."""
        self._forget()
        # training cuts a drive off after a minute; here the car just keeps going
        self.env.settings = self.env.settings.replace(
            episode_seconds=NO_LIMIT,
            random_start=not self.together,
            both_directions=not self.together,
        )
        self.env.side_by_side = True  # or cars starting together would look like one
        self._prepare_your_car()
        self.obs = self.env.reset(track=self.tracks[self.track_index])
        self.env.tune(self.tuning)
        self._show(Scene.from_env(self.env, np.zeros(self.env.n)))

    def _forget(self, cars: np.ndarray | None = None) -> None:
        """Empty the memory of a driver that has one, for all or some cars."""
        forget = getattr(self.agent, "forget", None)
        if forget is not None:
            forget(cars)

    def _pressed(self) -> Keys:
        k, key = self.keys, pyglet.window.key
        names = (key.LEFT, key.RIGHT, key.UP, key.DOWN, key.SPACE)
        return Keys(*(float(k[name]) for name in names))

    def step(self) -> None:
        env = self.env
        context = env.context
        actions = np.zeros((env.n, 3))
        if self.agent is not None:
            action = self.agent.choose_action(self.obs, context, deterministic=True)
            actions = self.agent.to_controls(action)
        if self.human:
            st = env.state
            vx, vy = float(st.vx[0]), float(st.vy[0])
            grip = env.condition.good_grip if env.condition.looked_after[0] else 1.0
            faster = self.tuning.top_speed
            p = replace(
                env.params,
                mu=env.params.mu * grip * self.tuning.grip,
                max_speed=env.params.max_speed * faster,
                max_accel=env.params.max_accel * max(faster, 1.0) * self.tuning.power,
            )
            room = gentle(steering_room(vx, vy, p), vx, vy, p)
            gas = min(gas_room(vx, vy, p), max(self.steering.top_speed - vx + 0.1, 0.0))
            pressed = self.presses.take(self._pressed())
            actions[0] = self.steering.controls(pressed, env.agent_dt, room, gas)
        out = env.step(actions)
        if self.recorder is not None:
            self.recorder.record(self.obs, context, actions[0], out)
        self.obs = out.obs
        self.sim_time += env.agent_dt
        done = out.terminated | out.truncated
        self._forget(done)
        self.scene = Scene.from_env(env, np.where(done, 0.0, env.travelled / env.track.length))

    def run_steps(self, dt: float) -> None:
        """Every step that is due. A timer of 20 a second would lose the ones that a slow frame
        holds up, and the cars would stop for a moment each time."""
        step = self.env.agent_dt
        self.owed = min(self.owed + dt, MOST_OWED * step)
        while self.owed >= step:
            self.owed -= step
            self.tick()

    def tick(self) -> None:
        """20 times a second."""
        self._take_driver()
        if self.new_name and not self.loader.name:
            self.name_training(self.new_name)
        if self.training is not None:
            self._follow_training()
            return
        if self.paused or self.draw_tool.active:
            return
        started = time.perf_counter()
        if self.playback is not None:
            self.playback.advance(self.speed or 4)
            self.scene = self.playback.scene()
        elif self.speed:
            for _ in range(self.speed):
                self.step()
        else:
            while time.perf_counter() - started < MAX_STEP_TIME:
                self.step()
        self.timeline.add(self.scene, started - self.owed, started)

    # --- camera ---

    def fit(self) -> None:
        """The whole track in the window."""
        track = self.scene.track
        walls = np.vstack([track.left_wall, track.right_wall])
        self.camera.fit(walls.min(axis=0), walls.max(axis=0))

    def follow(self, on: bool) -> None:
        if on and self.camera.chasing:
            self.chase(False)
        self.camera.following = on
        if on and self.camera.zoom < FOLLOW_ZOOM:
            self.camera.zoom_at(FOLLOW_ZOOM / self.camera.zoom, self.width / 2, self.height / 2)

    def chase(self, on: bool) -> None:
        """The view behind the watched car, turning with it, as if driving."""
        self.camera.chasing = on
        if on:
            self.camera.following = False
            self.camera.scale = max(self.camera.scale, self.height / CHASE_VIEW)
        else:
            self.camera.angle = 0.0

    def read_keys(self, dt: float) -> None:
        """60 times a second."""
        self.presses.add(self._pressed(), dt)

    def _move_camera(self, sc: Scene) -> None:
        """Glide after the watched car. Only when drawing, and with the scene that is drawn: at
        any other moment the car is somewhere else, and it would jump on the screen."""
        now = time.perf_counter()
        dt, self.drawn_at = min(now - self.drawn_at, 0.1), now
        i = min(self.focus, sc.n - 1)
        car = np.array([sc.x[i], sc.y[i]])
        self.camera.follow(car, dt)
        self.camera.chase(car, float(sc.yaw[i]), dt)

    # --- drawing ---

    def _show(self, scene: Scene) -> None:
        """Show other cars, on their track."""
        self.scene = scene
        self.timeline = Timeline(scene, self.env.agent_dt)
        self.focus = min(self.focus, scene.n - 1)
        self._show_track()
        self.fit()

    def _show_track(self) -> None:
        # slippery patches are only where this window's own cars drive
        here = self.scene.track is self.env.track
        self.world.use_track(self.scene.track, self.env.patches if here else np.zeros((0, 4)))

    def shown(self) -> Scene:
        """Where to draw the cars right now: somewhere between the last steps."""
        return self.timeline.at(time.perf_counter())

    def on_draw(self) -> None:
        with self.smooth_edges.drawing(*self.get_framebuffer_size()):
            self._draw_all()

    def _draw_all(self) -> None:
        self.clear()
        if self.draw_tool.active:
            self.view = metres_to_pixels(self.camera, self.width, self.height)
            self.draw_tool.draw()
            self.view = Mat4()
        else:
            here = self.training is None and self.playback is None
            sc = self.shown()
            self.focus = min(self.focus, sc.n - 1)
            self._move_camera(sc)
            env = self.env if here else None
            self.world.draw(self, sc, self.focus, self.camera, env)
        self._show_cards()
        self.menu.update()
        self.ui_batch.draw()
        if self.welcome.visible:
            self.top_batch.draw()

    def menu_changed(self) -> None:
        """Something in the open panel changed size."""
        self.menu.refresh_panel()

    def _show_cards(self) -> None:
        """The cards at the top, each only while it has something to show."""
        if self.draw_tool.active:  # the drawing tools are there then
            self.hud.delete()
            self.train_card.delete()
            return
        if not self.hud.built:
            self.hud.build(self.ui_batch, None)
        self.hud.show(hud_info(self))
        if (run := self.training) is not None:
            if not self.train_card.built:
                self.train_card.build(self.ui_batch, None)
            self.train_card.show(
                "Training", run.phase, run.lines(), run.tests, run.numbers.get("cleared")
            )

    @property
    def ui_scale(self) -> float:
        """Logical points to window pixels. Where pyglet already scales the window (macOS),
        window and framebuffer sizes differ and we only add the user's setting."""
        fb_width = self.get_framebuffer_size()[0] or self.width
        return self.scale * self.width / fb_width * self.ui_setting

    def set_ui_scale(self, setting: float) -> None:
        self.ui_setting = setting
        self._layout_ui(rebuild=True)

    def _layout_ui(self, rebuild: bool = False) -> None:
        ui, margin = self.ui_scale, PAD * self.ui_scale
        # cards along the top: the bottom belongs to the menu and its panels
        other = self.train_card.measure(ui)[0] + margin if self.training is not None else 0.0
        self.hud.room = self.width - 2 * margin - other
        for card, right in ((self.hud, False), (self.train_card, True)):
            w, h = card.measure(ui)
            x = self.width - w - margin if right else margin
            card.place(x, self.height - h - margin, w, h, ui)
        self.menu.keep_clear = self.hud.rect
        self.menu.pixel_ratio = (self.get_framebuffer_size()[0] or self.width) / self.width
        self.menu.layout(self.width, self.height, ui)
        if self.welcome.visible:
            self.welcome.layout(self.width, self.height, ui)
        if rebuild:
            self.menu.delete()
            self.menu.build(self.ui_batch, None)
            for card in (self.hud, self.train_card):
                card.delete()
            if self.training is not None:
                self.train_card.build(self.ui_batch, None)
            if self.welcome.visible:
                self.welcome.build(self.top_batch, None)

    def picture(self) -> Image.Image:
        """What the window shows now."""
        self.switch_to()
        self.on_draw()
        data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        raw = data.get_data("RGBA", data.width * 4)
        return Image.frombytes("RGBA", (data.width, data.height), raw).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )

    # --- keys and mouse: every event goes to the router, which knows who gets it (clicks.py) ---

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        self.router.dispatch("on_key_press", symbol, modifiers)

    def on_text(self, text: str) -> None:
        self.router.dispatch("on_text", text)

    def on_text_motion(self, motion: int) -> None:
        self.router.dispatch("on_text_motion", motion)

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        self.router.dispatch("on_mouse_press", x, y, button, modifiers)

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, mods: int) -> None:
        self.router.dispatch("on_mouse_drag", x, y, dx, dy, buttons, mods)

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> None:
        self.router.dispatch("on_mouse_release", x, y, button, modifiers)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> None:
        self.router.dispatch("on_mouse_scroll", x, y, scroll_x, scroll_y)

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> None:
        self.router.dispatch("on_mouse_motion", x, y, dx, dy)
        self._update_cursor()

    def on_mouse_leave(self, x: int, y: int) -> None:
        self.router.dispatch("on_mouse_leave", x, y)
        self._update_cursor()

    def _update_cursor(self) -> None:
        """A hand over anything that can be clicked."""
        over = self.menu.hovered is not None
        over = over or (self.welcome.visible and self.welcome.over is not None)
        if over != self.hand_cursor:
            self.hand_cursor = over
            cursor = self.CURSOR_HAND if over else self.CURSOR_DEFAULT
            self.set_mouse_cursor(self.get_system_mouse_cursor(cursor))

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self.camera.resize(width, height)
        if hasattr(self, "router"):
            self._layout_ui(rebuild=True)

    def on_close(self) -> None:
        if self.training is not None:
            self.training.stop(wait=STOP_WAIT)  # let it save, so the run can be resumed
            self.training.kill()
        super().on_close()


def saved_track_files() -> list[Path]:
    return sorted(tracks_dir().glob("*.track.json"))
