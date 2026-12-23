"""Viewer: watch a policy drive, drive yourself, or watch a training run learn.

Mouse: wheel zooms at the cursor, drag pans. Keys: F fit the track, C follow the focused car,
V chase view, Tab next car, N next track, D draw a track, P pause, 1-5 the menu's modes (Watch,
Drive, Train, Tracks, Car), Esc close the panel or quit. In drive mode you drive car 1 with the
arrows and Space (handbrake); a policy, if given, drives the others. Train > Start training runs
a trainer in its own process and shows its cars instead. Drawn tracks are saved to the tracks
folder and join the ones you can cycle through. Opened with nothing to show, it starts on a
welcome screen with the four things you can do.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Hashable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyglet
from PIL import Image, ImageFilter
from pyglet import shapes
from pyglet.math import Mat4, Vec3

from sdc.app.camera import Camera
from sdc.app.clicks import InputRouter
from sdc.app.draw_tool import DrawTool
from sdc.app.hud import HudCard, HudInfo, LapTimer, StatsCard
from sdc.app.keyboard import Keys, Steering
from sdc.app.live_training import LocalTraining
from sdc.app.menu import BottomMenu
from sdc.app.panels import best_index, tabs
from sdc.app.playback import Playback
from sdc.app.props import (
    image_scale,
    pick,
    prop_image,
    shadow_image,
    shadow_offset,
    walking_frame,
)
from sdc.app.scene import Scene
from sdc.app.themes import DEFAULT, Theme, bake, get_theme
from sdc.app.track_drawing import Stroke
from sdc.app.welcome import Welcome
from sdc.app.widgets import ACCENT, PAD
from sdc.paths import ensure_dir, runs_dir, tracks_dir
from sdc.settings import SettingsError
from sdc.simulator import rewards
from sdc.simulator.car import Car
from sdc.simulator.car_condition import Tuning
from sdc.simulator.env import BatchedEnv, End
from sdc.simulator.obstacles import ObstacleSettings
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.rewards import RewardWeights
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track, TrackSpec
from sdc.training.demos import DemoRecorder
from sdc.training.library import RunInfo, list_runs

if TYPE_CHECKING:  # TensorFlow takes seconds to load; driving and drawing don't need it
    from sdc.drivers.base import Agent
    from sdc.training.settings import TrainSettings

BEAM = (80, 220, 255)
SHADOWS = pyglet.graphics.Group(order=0)  # obstacle shadows, under every obstacle
TRACK_CACHE = 8  # baked track images kept, so cycling tracks or themes doesn't redraw them
FOLLOW_ZOOM = 4.0  # zoom used when following starts from further out
CHASE_VIEW = 15.0  # metres of track the window's height shows when the chase view starts
NO_LIMIT = 1e6  # seconds: someone driving by hand isn't reset for standing still
MAX_STEP_TIME = 0.012  # seconds of stepping per tick at "max" speed, so the window stays smooth
STOP_WAIT = 60.0  # seconds a stopping run gets to save before it's killed


def car_texture(car: Car) -> tuple[pyglet.image.AbstractImage, tuple[float, float, float, float]]:
    """The car image with a soft shadow, plus the car's own opaque box (x, y, w, h) in image
    pixels, y up; the shadow lies outside the box, so the footprint is unchanged."""
    img = Image.open(car.image_path).convert("RGBA")
    if car.profile.image_forward == "right":
        img = img.rotate(90, expand=True)
    pad = max(img.size) // 10
    padded = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad))
    padded.paste(img, (pad, pad))
    img = padded
    shadow = img.getchannel("A").filter(ImageFilter.GaussianBlur(pad / 3))
    shadow = shadow.point(lambda a: a * 0.5)
    alpha = np.asarray(img)[:, :, 3] > car.profile.footprint_alpha * 255
    under = Image.new("RGBA", img.size, (0, 0, 0, 0))
    under.putalpha(shadow)
    img = Image.alpha_composite(under, img)
    rows, cols = np.nonzero(alpha)
    h = img.height
    r0, r1, c0, c1 = int(np.min(rows)), int(np.max(rows)), int(np.min(cols)), int(np.max(cols))
    box = (c0, h - 1 - r1, c1 - c0 + 1, r1 - r0 + 1)
    raw = pyglet.image.ImageData(img.width, img.height, "RGBA", img.tobytes(), -img.width * 4)
    return raw, tuple(float(v) for v in box)  # type: ignore[return-value]


def mipmapped(rgba: np.ndarray) -> pyglet.image.Texture:
    """A texture from (rows, cols, 4) uint8, row 0 at the bottom, with mipmaps."""
    rows, cols = rgba.shape[:2]
    # ImageData.get_mipmapped_texture builds the mipmaps before uploading the pixels, which
    # some drivers refuse; upload first, then build them
    texture = pyglet.image.ImageData(cols, rows, "RGBA", rgba.tobytes()).get_texture()
    gl = pyglet.gl
    gl.glBindTexture(texture.target, texture.id)
    gl.glGenerateMipmap(texture.target)
    gl.glTexParameteri(texture.target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
    return texture


# the obstacle choices in the Tracks panel
OBSTACLE_KINDS = (
    ObstacleSettings(),
    ObstacleSettings(per_10m=0.5),
    ObstacleSettings(per_10m=0.5, speed=(0.3, 1.0), radius=(0.2, 0.3)),
)


class Viewer(pyglet.window.Window):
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
        super().__init__(1280, 860, "sdc drive" if human else "sdc viewer", resizable=True)
        self.env, self.agent, self.tracks, self.human = env, agent, tracks, human
        self.train_settings = train_settings
        self.keys = pyglet.window.key.KeyStateHandler()
        self.steering = Steering()
        self.push_handlers(self.keys)
        self.last_end = ""
        self.track_index = 0
        self.focus = 0
        self.paused = False
        self.speed = 1  # local: steps per tick; training: times real time. 0 = flat out
        self.show_sensors = True
        self.ui_setting = 1.0
        self.last_terms = np.zeros(len(rewards.TERMS))
        self.sim_time = 0.0  # seconds the window's own cars have driven, for lap times
        self.lap_timer = LapTimer()
        self.training: LocalTraining | None = None
        self.playback: Playback | None = None
        self.library_status = ""
        self.driver_name = ""  # the run whose policy drives, when one does
        self.loaded: tuple[str, Any, Any] | None = None  # (run, env, agent) from watch_live
        self.loading = ""  # the run watch_live is loading
        self.recorder: DemoRecorder | None = None
        self.train_status = ""  # how the last training run ended
        self.hand_cursor = False
        self.demo_status = ""
        self.draw_status = ""  # how the last drawing ended
        self.train_tracks_mode = 0  # see set_train_tracks
        self.tuning = Tuning()  # the Car panel's changes, kept when the env is rebuilt
        self.stats: dict[str, Any] = {}
        self.obs = self._fresh(env.reset(track=tracks[0]))
        self.scene = Scene.from_env(env, np.zeros(env.n))
        self.before = self.scene  # the scene one step back, to draw the cars between the two
        self.stepped_at = time.perf_counter()
        self.texture, self.box = car_texture(env.car)
        bx, by, bw, bh = self.box
        self.texture.anchor_x, self.texture.anchor_y = int(bx + bw / 2), int(by + bh / 2)
        self.theme: Theme = get_theme(theme)
        self.static = pyglet.graphics.Batch()
        self.dynamic = pyglet.graphics.Batch()
        self.prop_batch = pyglet.graphics.Batch()
        self.props: list[tuple[pyglet.sprite.Sprite, pyglet.sprite.Sprite]] = []  # shadow, prop
        self.prop_keys: list[tuple[str, int]] = []
        self.prop_textures: dict[tuple[str, int, bool], Any] = {}
        self.prop_yaw = np.zeros(0)
        # (track, theme, patches) -> texture, origin, metres per pixel
        self.track_images: dict[tuple[str, ...], tuple[Any, np.ndarray, float]] = {}
        self.beams: list[shapes.Line] = []
        self.hits: list[shapes.Circle] = []
        self.cars: list[pyglet.sprite.Sprite] = []
        # a ring under the watched car, shown when other cars share the track
        self.marks = pyglet.graphics.Batch()
        self.ring = shapes.Arc(0, 0, 10, thickness=3, color=ACCENT[:3], batch=self.marks)
        self.ring.opacity = 200
        self.camera = Camera(self.width, self.height)
        self._build_track()
        self.fit()
        self.draw_tool = DrawTool(self)
        self.menu = BottomMenu(tabs(self))
        self.menu.pinned = lambda: self.draw_tool.active  # the track tools stay while drawing
        self.hud = HudCard()
        self.train_card = StatsCard("Training", 5)
        self.ui_batch = pyglet.graphics.Batch()
        self.top_batch = pyglet.graphics.Batch()  # the welcome screen, over everything
        self.welcome = Welcome(
            [
                ("Watch the AI drive", "a car that taught\nitself to race", self.watch_best),
                ("Drive yourself", "arrow keys and Space", self.drive),
                ("Train a new driver", "pick a goal, watch\nit learn", self.train),
                ("Build a track", "draw one, or get\na random one", self.build_tracks),
            ],
            on_close=self._layout_ui,
        )
        self.welcome.visible = welcome
        layers = [self.welcome, self.menu, self.draw_tool, CameraControls(self), Shortcuts(self)]
        self.router = InputRouter(*layers)
        self._layout_ui(rebuild=True)
        pyglet.clock.schedule_interval(self.tick, env.agent_dt)
        pyglet.clock.schedule_interval(self.animate, 1 / 60)

    # --- actions (keys and menu) ---

    def next_track(self) -> None:
        if self.playback is not None:
            self.playback.next_track()
            self.scene = self.playback.scene()
            self._build_track()
            self.fit()
            return
        self.show_track((self.track_index + 1) % len(self.tracks))

    def show_track(self, index: int) -> None:
        if self.training is not None or self.playback is not None or self.draw_tool.active:
            return  # the trainer picks its tracks
        self.track_index = index
        self.obs = self._fresh(self.env.reset(track=self.tracks[index]))
        self.scene = Scene.from_env(self.env, np.zeros(self.env.n))
        self._build_track()
        self.fit()

    def set_theme(self, name: str) -> None:
        """Redraw the track in another look (themes.THEMES)."""
        self.theme = get_theme(name)
        self._build_track()

    def generate_track(self) -> None:
        seed = int(time.time() * 1000) % 1_000_000
        self.tracks.append(TrackPool(1, seed=seed).tracks[0])
        self.show_track(len(self.tracks) - 1)

    # --- the welcome screen's four choices ---

    def watch_best(self) -> None:
        """The Watch panel, and the best recorded drive if nothing is driving yet."""
        self.menu.show("Watch")
        if self.agent is not None or self.playback is not None:
            return
        found = [r for r in list_runs(runs_dir()) if (r.folder / "best.keras").exists()]
        recorded = [r for r in found if r.recorded()]
        if recorded:
            self.watch_recording(recorded[0], recorded[0].recorded()[best_index(recorded[0])])
        elif found:
            self.watch_live(found[0])

    def drive(self) -> None:
        self.set_human(True)
        self.menu.show("Drive")

    def train(self) -> None:
        self.menu.show("Train")

    def build_tracks(self) -> None:
        self.menu.show("Tracks")

    # --- library ---

    def watch_recording(self, run: RunInfo, transitions: int) -> None:
        """Replay what `run` drove in its evaluation at `transitions`."""
        if self.training is not None:
            self.library_status = "stop training to watch a replay"
            return
        try:
            self.playback = Playback(run, transitions)
        except (OSError, ValueError, KeyError) as e:
            self.library_status = f"can't read that replay: {e}"[:70]
            return
        self.human = False
        self.set_recording(False)
        self.library_status = ""
        self.focus = 0
        self.scene = self.playback.scene()
        self._build_track()
        self.fit()

    def watch_live(self, run: RunInfo) -> None:
        """Let the run's best policy drive the cars here, with the car and physics it learned
        with. Loading it takes a while (TensorFlow), so a thread does it and `tick` swaps it in."""
        if self.training is not None:
            self.library_status = "stop training to watch a driver"
            return
        if self.loading:
            return
        if not (run.folder / "best.keras").exists():
            self.library_status = f"{run.name} has no saved driver yet"
            return
        self.loading, self.library_status = run.name, f"loading {run.name}..."
        cars, track = self.env.n, self.tracks[self.track_index]

        def load() -> None:
            try:
                from sdc.drivers.load import load_player
                from sdc.training.settings import TrainSettings

                settings = TrainSettings.load(run.folder / "settings.json")
                env = BatchedEnv(Car.builtin(settings.car), track, settings.env.replace(cars=cars))
                path = run.folder / "best.keras"
                agent = load_player(path, env.obs_size, env.context_size, settings.sac)
                self.loaded = (run.name, env, agent)
            except Exception as e:  # a broken run folder shouldn't take the window down
                self.loaded = (run.name, None, f"can't load {run.name}: {e}"[:70])

        threading.Thread(target=load, daemon=True).start()

    def _take_loaded(self) -> None:
        assert self.loaded is not None
        name, env, agent = self.loaded
        self.loaded, self.loading = None, ""
        if env is None or self.training is not None:
            self.library_status = agent if env is None else "stop training to watch a driver"
            return
        self.stop_playback()
        self.set_recording(False)
        self.human = False
        self.env, self.agent, self.driver_name = env, agent, name
        self.library_status = ""
        for sprite in self.cars:
            sprite.delete()
        self.cars = []
        self.texture, self.box = car_texture(env.car)
        bx, by, bw, bh = self.box
        self.texture.anchor_x, self.texture.anchor_y = int(bx + bw / 2), int(by + bh / 2)
        self.obs = self._fresh(env.reset(track=self.tracks[self.track_index]))
        self.scene = Scene.from_env(env, np.zeros(env.n))
        self._build_track()
        self.fit()

    def stop_playback(self) -> None:
        if self.playback is None:
            return
        self.playback = None
        self.scene = Scene.from_env(self.env, np.zeros(self.env.n))
        self.focus = min(self.focus, self.scene.n - 1)
        self._build_track()
        self.fit()

    # --- drawing ---

    def start_drawing(self, stroke: Stroke | None = None) -> None:
        if self.training is not None:
            self.draw_status = "stop training to draw"
            return
        self.stop_playback()
        self.camera.following = False
        self.draw_tool.start(stroke)
        self.draw_status = ""
        self.menu.show("Tracks")  # its drawing tools: undo, close the loop, save

    def continue_drawing(self) -> None:
        """Carry on from the end of the track on show, if it's open."""
        try:
            stroke = Stroke.continue_from(self.scene.track.spec)
        except ValueError as e:
            self.draw_status = str(e)
            return
        self.start_drawing(stroke)

    def cancel_drawing(self) -> None:
        self.draw_tool.stop()
        self.draw_status = "drawing dropped"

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
            self.draw_status = f"can't use it yet: {e}"[:70]
            return
        spec.save(ensure_dir(tracks_dir()) / f"{name}.track.json")
        self.draw_tool.stop()
        self.tracks.append(track)
        self.show_track(len(self.tracks) - 1)
        kind = "loop" if spec.closed else "open track"
        self.draw_status = f"saved {kind} {name}, {track.length:.0f} m"

    def set_drift(self, on: bool) -> None:
        """Drift physics for the cars here: tyres slide and the handbrake locks the rear."""
        env = self.env
        env.settings = env.settings.replace(drift=on)
        env.car_drift[:] = on

    def set_obstacles(self, kind: int) -> None:
        """0: a clear track, 1: cones, tyres and the like standing on it, 2: people walking."""
        if self.training is not None:
            return
        self._rebuild_env(obstacles=OBSTACLE_KINDS[kind])

    def set_cars(self, n: int) -> None:
        """How many cars share the track here. Training uses its own number."""
        if self.training is not None or n == self.env.n:
            return
        self._rebuild_env(cars=n)

    def _rebuild_env(self, **change: Any) -> None:
        old = self.env
        n = change.get("cars", old.n)
        self.env = BatchedEnv(old.car, old.track, old.settings.replace(**change))
        self.env.set_rewards(
            RewardWeights(**dict(zip(rewards.TERMS, map(float, old.weights), strict=True)))
        )
        self.obs = self._fresh(self.env.reset(track=self.tracks[self.track_index]))
        self.scene = Scene.from_env(self.env, np.zeros(n))
        self.focus = min(self.focus, n - 1)

    def next_car(self) -> None:
        self.focus = (self.focus + 1) % self.scene.n

    def pick_car(self, x: float, y: float) -> bool:
        """Watch the car under the cursor, if there is one."""
        sc = self.shown()
        if sc.n < 2 or self.draw_tool.active:
            return False
        d = np.hypot(*(self.to_screen(np.column_stack([sc.x, sc.y])) - (x, y)).T)
        k = int(np.argmin(d))
        if d[k] > max(20.0, self.env.params.length * self.camera.scale):
            return False
        self.focus = k
        return True

    def set_paused(self, on: bool) -> None:
        self.paused = on
        if self.training is not None:
            self.training.pause(on)

    def set_speed(self, speed: int) -> None:
        self.speed = speed
        if self.training is not None:
            self.training.set_speed(speed)

    def set_sensors(self, on: bool) -> None:
        self.show_sensors = on
        for shape in (*self.beams, *self.hits):
            shape.visible = on

    def set_human(self, on: bool) -> None:
        if on and self.training is not None:
            # the window shows the trainer's cars then and doesn't step its own, so the keys
            # would have nothing to drive
            self.demo_status = "stop training to drive"
            return
        self.human = on
        if on:
            self.stop_playback()
            self.focus = 0
            self.chase(True)
            # no reset for standing still or taking your time (the env reads these every step)
            env = self.env
            env.settings = env.settings.replace(stall_seconds=NO_LIMIT, episode_seconds=NO_LIMIT)

    def set_recording(self, on: bool) -> None:
        """Record your drive; turning it off saves it to the demos folder."""
        if on:
            self.set_human(True)
            self.recorder = DemoRecorder()
            self.demo_status = "recording"
        elif self.recorder is not None:
            if len(self.recorder):
                path = self.recorder.save()
                self.demo_status = f"saved {len(self.recorder)} steps as {path.stem}"
            else:
                self.demo_status = "nothing recorded"
            self.recorder = None

    def set_tuning(self, tuning: Tuning) -> None:
        self.tuning = tuning
        self.env.tune(tuning)

    def set_train_tracks(self, mode: int) -> None:
        """0: generated tracks, 1: those plus your saved ones, 2: only your saved ones."""
        self.train_tracks_mode = mode

    def toggle_training(self) -> None:
        if self.training is None:
            overrides: dict[str, Any] = {}
            if self.train_tracks_mode:
                names = [p.name.removesuffix(".track.json") for p in saved_track_files()]
                if not names:
                    self.train_status = "no saved tracks yet: draw one in Tracks"
                    return
                overrides["track_files"] = tuple(names)
                if self.train_tracks_mode == 2:
                    overrides["train_tracks"] = 0
            # the goal picked in Train: the weights the window's cars drive with now
            weights = RewardWeights(
                **dict(zip(rewards.TERMS, map(float, self.env.weights), strict=True))
            )
            overrides["env"] = {"rewards": weights} | ({"drift": True} if weights.drift else {})
            self.set_recording(False)
            self.stop_playback()
            self.human = False
            folder = runs_dir() / time.strftime("ui-%Y%m%d-%H%M%S")
            self.training = LocalTraining(folder, self.train_settings, self.speed, overrides)
            self.training.pause(self.paused)
            self.stats = {"run": folder.name, "status": "starting"}
            self.train_status = ""
            self.train_card.build(self.ui_batch, None)
        elif not self.training.stop_asked:
            self.training.stop()
            self.stats["status"] = "saving"
        else:  # pressed again while saving: don't wait
            self.training.kill()
            self.train_status = f"{self.stats['run']}: stopped without saving the last minutes"

    def _end_training(self) -> None:
        self.training = None
        self.train_card.delete()
        self.scene = Scene.from_env(self.env, np.zeros(self.env.n))
        self.focus = min(self.focus, self.scene.n - 1)
        self._build_track()

    # --- UI scale ---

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

    # --- camera ---

    def fit(self) -> None:
        track = self.scene.track
        walls = np.vstack([track.left_wall, track.right_wall])
        self.camera.fit(walls.min(axis=0), walls.max(axis=0))

    def chase(self, on: bool) -> None:
        """The view behind the focused car, turning with it, as if driving."""
        cam = self.camera
        cam.chasing = on
        if on:
            cam.following = False
            cam.scale = max(cam.scale, self.height / CHASE_VIEW)
        else:
            cam.angle = 0.0

    def follow(self, on: bool) -> None:
        if on and self.camera.chasing:
            self.chase(False)
        self.camera.following = on
        if on and self.camera.zoom < FOLLOW_ZOOM:
            self.camera.zoom_at(FOLLOW_ZOOM / self.camera.zoom, self.width / 2, self.height / 2)

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        return self.camera.to_screen(points)

    def shown(self) -> Scene:
        """Where to draw the cars right now: between the last two steps."""
        if self.training is not None:
            return self.scene
        t = (time.perf_counter() - self.stepped_at) / self.env.agent_dt
        return self.scene.since(self.before, t)

    def animate(self, dt: float) -> None:
        sc = self.shown()
        i = min(self.focus, sc.n - 1)
        self.camera.follow(np.array([sc.x[i], sc.y[i]]), dt)
        self.camera.chase(np.array([sc.x[i], sc.y[i]]), float(sc.yaw[i]), dt)

    def _build_track(self) -> None:
        """The track in world coordinates (metres); the view matrix places it on screen."""
        track = self.scene.track
        self.static = pyglet.graphics.Batch()
        r, g, b = (c / 255 for c in self.theme.background)
        pyglet.gl.glClearColor(r, g, b, 1.0)
        # low-grip patches are painted in, but only where this window's own cars drive
        found = self.env.patches if track is self.env.track else np.zeros((0, 4))
        key = (track.spec.content_hash(), self.theme.name, found.tobytes().hex())
        if key not in self.track_images:
            baked = bake(track, self.theme, found)
            # mipmaps, so the grass and asphalt grain don't shimmer when zoomed out
            self.track_images[key] = (mipmapped(baked.rgba), baked.origin, baked.pixel)
            while len(self.track_images) > TRACK_CACHE:
                self.track_images.pop(next(iter(self.track_images)))
        texture, origin, pixel = self.track_images[key]
        self.road = pyglet.sprite.Sprite(texture, batch=self.static)
        self.road.position = (float(origin[0]), float(origin[1]), 0)
        self.road.scale = pixel

    def _prop_texture(self, kind: str, variant: int, shadow: bool = False) -> Any:
        key = (kind, variant, shadow)
        if key not in self.prop_textures:
            texture = mipmapped((shadow_image if shadow else prop_image)(kind, variant))
            texture.anchor_x, texture.anchor_y = texture.width // 2, texture.height // 2
            self.prop_textures[key] = texture
        return self.prop_textures[key]

    def _draw_obstacles(self) -> None:
        """Obstacles as props, sized to the discs the physics collides with. Drawn in world
        coordinates; they move and are laid out afresh now and then, so this runs every frame."""
        env = self.env
        mine = self.training is None and self.playback is None and self.scene.track is env.track
        discs = env.discs if mine else np.zeros((0, 3))
        while len(self.props) < len(discs):
            # all shadows first, then the props, biggest first so small ones stay on top
            slot = len(self.props)
            shadow = pyglet.sprite.Sprite(
                self._prop_texture("cone", 0, True), batch=self.prop_batch, group=SHADOWS
            )
            group = pyglet.graphics.Group(order=1 + slot)
            prop = pyglet.sprite.Sprite(
                self._prop_texture("cone", 0), batch=self.prop_batch, group=group
            )
            self.props.append((shadow, prop))
            self.prop_keys.append(("cone", 0))
        while len(self.props) > len(discs):
            for sprite in self.props.pop():
                sprite.delete()
            self.prop_keys.pop()
        if len(self.prop_yaw) != len(discs):
            self.prop_yaw = np.arange(len(discs), dtype=np.float64) * 2.39996  # fixed scatter
        o = env.settings.obstacles
        walking = o.speed[1] > 0
        now = time.monotonic()
        for slot, k in enumerate(np.argsort(-discs[:, 2], kind="stable")):
            x, y, r = discs[k]
            if walking:
                vx, vy = env.disc_velocity[k]
                speed = math.hypot(vx, vy)
                if speed > 1e-6:
                    self.prop_yaw[k] = math.atan2(vy, vx)
                key = (walking_frame(now + k, speed, r), int(k) % 5)
            else:
                key = (pick(int(k), r, *o.radius, self.theme.props), int(k) % 5)
            shadow, prop = self.props[slot]
            if key != self.prop_keys[slot]:
                prop.image = self._prop_texture(*key)
                shadow.image = self._prop_texture(*key, shadow=True)
                self.prop_keys[slot] = key
            turn, scale = -math.degrees(self.prop_yaw[k]), image_scale(r)
            dx, dy = shadow_offset(r)
            prop.update(x=x, y=y, rotation=turn, scale=scale)
            shadow.update(x=x + dx, y=y + dy, rotation=turn, scale=scale)
        self.prop_batch.draw()

    def _match_shapes(self) -> None:
        """As many sprites as cars and lines as beams; a training run can differ from ours."""
        sc = self.scene
        while len(self.cars) < sc.n:
            self.cars.append(pyglet.sprite.Sprite(self.texture, batch=self.dynamic))
        while len(self.cars) > sc.n:
            self.cars.pop().delete()
        if len(self.beams) != len(sc.angles):
            for shape in (*self.beams, *self.hits):
                shape.delete()
            color = (*BEAM, 110)
            self.beams = [
                shapes.Line(0, 0, 0, 0, thickness=1, color=color, batch=self.dynamic)
                for _ in sc.angles
            ]
            self.hits = [
                shapes.Circle(0, 0, 2.5, color=BEAM, batch=self.dynamic) for _ in sc.angles
            ]
            self.set_sensors(self.show_sensors)

    # --- loop ---

    def tick(self, dt: float) -> None:
        if self.loaded is not None:
            self._take_loaded()
        if self.training is not None:
            self._poll_training()
            return
        if not self.paused and not self.draw_tool.active:
            self.before, self.stepped_at = self.scene, time.perf_counter()
        if self.playback is not None:
            if not self.paused:
                self.playback.advance(self.speed or 4)
                self.scene = self.playback.scene()
            return
        if self.paused or self.draw_tool.active:
            return
        if self.speed:
            for _ in range(self.speed):
                self.step()
            return
        start = time.perf_counter()
        while time.perf_counter() - start < MAX_STEP_TIME:
            self.step()

    def _fresh(self, obs: np.ndarray) -> np.ndarray:
        """Observations of a reset env, with the driver's memory (if it has one) emptied."""
        forget = getattr(self.agent, "forget", None)
        if forget is not None:
            forget()
        return obs

    def step(self) -> None:
        env = self.env
        if (
            env.condition.tuning != self.tuning
        ):  # a new env: a driver loaded, or the number of cars changed
            env.tune(self.tuning)
        if self.agent is None:
            actions = np.zeros((env.n, 3))
        else:
            actions = self.agent.to_controls(
                self.agent.choose_action(self.obs, env.context, deterministic=True)
            )
        if self.human:
            k, key = self.keys, pyglet.window.key
            pressed = Keys(k[key.LEFT], k[key.RIGHT], k[key.UP], k[key.DOWN], k[key.SPACE])
            actions[0] = self.steering.controls(pressed, env.agent_dt)
        context = env.context
        out = env.step(actions)
        self.sim_time += env.agent_dt
        if self.recorder is not None and self.human:
            self.recorder.record(self.obs, context, actions[0], out)
        self.obs = out.obs
        self.last_terms = out.terms[self.focus]
        done = out.terminated | out.truncated
        forget = getattr(self.agent, "forget", None)
        if forget is not None:  # a driver with memory starts a new drive empty
            forget(done)
        if done[self.focus]:
            self.last_end = f"last: {End(int(out.end[self.focus])).name.lower()} "
            self.last_end += f"after {out.episode_progress[self.focus] / env.track.length:.2f} laps"
        self.scene = Scene.from_env(env, np.where(done, 0.0, env.travelled / env.track.length))

    def _poll_training(self) -> None:
        assert self.training is not None
        for kind, data in self.training.poll():
            if kind == "start":
                self.stats.update(status="training", goal=data["goal"])
                self.scene.angles, self.scene.mount = data["angles"], data["mount"]
            elif kind == "track":
                self.scene.track = Track(data["spec"])
                self._build_track()
                self.fit()
            elif kind == "frame":
                self.scene.update(data)
                self.stats.update(
                    transitions=data["transitions"],
                    episodes=data["episodes"],
                    epsilon=data["epsilon"],
                )
            elif kind == "log":
                self.stats.update(laps=data["laps"], score=data["return"])
            elif kind == "eval":
                self.stats.update(eval=data["laps"], best=data["best"])
            elif kind == "done":
                self.train_status = f"{self.stats['run']}: saved at {data['transitions']:,} steps"
            elif kind == "error":
                self.train_status = f"{self.stats['run']} failed: {data['message'][:60]}"
                print(data["trace"])
        asked = self.training.stop_asked
        if asked and self.training.alive and time.monotonic() - asked > STOP_WAIT:
            self.training.kill()
            self.train_status = f"{self.stats['run']}: saving took too long, stopped without it"
        if not self.training.alive:
            if not self.train_status:  # died without a word: killed, or crashed on start
                code = self.training.process.exitcode
                self.train_status = f"{self.stats['run']}: training process quit (exit {code})"
            self._end_training()

    def training_lines(self) -> list[tuple[str, str]]:
        s = self.stats

        def num(key: str, fmt: str = "{:.2f}") -> str:
            value = s.get(key)
            return "-" if value in (None, "") else fmt.format(value)

        done = s.get("transitions", 0) / s["goal"] if s.get("goal") else None
        return [
            ("Done", "-" if done is None else f"{done:.0%}"),
            ("Practice drives", num("episodes", "{:,}")),
            ("Laps per drive", num("laps", "{:.1f}")),
            ("Best test drive", "-" if s.get("best") is None else f"{s['best']:.1f} laps"),
            ("Trying new things", num("epsilon", "{:.0%}")),
        ]

    def hud_info(self) -> HudInfo:
        """What the HUD card shows about the watched car."""
        sc, i = self.scene, min(self.focus, self.scene.n - 1)
        dt, pb = self.env.agent_dt, self.playback
        of = f"ringed car, {sc.n - 1} faded copies" if sc.n > 1 else ""
        note, track = "", f"track {self.track_index + 1} of {len(self.tracks)}"
        key: Hashable
        if pb is not None:
            now, key = pb.t * dt, ("replay", pb.run.name, pb.transitions, pb.track)
            role, detail = "Replay", ", ".join(filter(None, [pb.run.name, of]))
            track = f"a test drive, track {pb.track + 1} of {len(pb.episodes)}"
        elif self.training is not None:
            now, key = 0.0, None
            role, detail = "Learning", of
            track = "practising on random tracks"
        else:
            now, key = self.sim_time, ("local", id(self.env), sc.track.spec.id)
            if self.human and i == 0:
                role, detail = "You", "car 1, arrows and Space"
            elif self.agent is not None:
                role = "AI driver"
                detail = ", ".join(filter(None, [self.driver_name, of]))
            else:
                role, detail = "No driver yet", of
        self.lap_timer.update(sc.laps, now, key)
        timed = key is not None
        return HudInfo(
            role,
            detail,
            abs(float(sc.vx[i])),
            max(float(sc.laps[i]), 0.0),
            self.lap_timer.current(i, now) if timed else None,
            self.lap_timer.best_lap(i) if timed else None,
            track,
            note,
            self.paused,
        )

    def _show_cards(self) -> None:
        """Each card built only while it has something to show."""
        drawing = self.draw_tool.active
        # while drawing, the Tracks panel shows the drawing's state and tools instead
        if drawing and self.hud.built:
            self.hud.delete()
        elif not drawing:
            if not self.hud.built:
                self.hud.build(self.ui_batch, None)
            self.hud.show(self.hud_info())
        if self.training is not None:
            phases = {"starting": "getting ready", "training": "learning", "saving": "saving"}
            plain = phases.get(self.stats.get("status", ""), "")
            self.train_card.show("Training", plain, self.training_lines())

    def on_draw(self) -> None:
        self.clear()
        cam = self.camera
        # world layer in metres: screen = scale * world + (half window - center * scale)
        half = Vec3(self.width / 2, self.height / 2, 0)
        centre = Vec3(-float(cam.center[0]), -float(cam.center[1]), 0)
        self.view = (
            Mat4.from_translation(half)
            @ Mat4.from_rotation(cam.angle, Vec3(0, 0, 1))
            @ Mat4.from_scale(Vec3(cam.scale, cam.scale, 1))
            @ Mat4.from_translation(centre)
        )
        if self.draw_tool.active:
            self.draw_tool.draw()
            self.view = Mat4()
            self._draw_ui()
            return
        self.static.draw()
        self._draw_obstacles()
        self.view = Mat4()
        self.focus = min(self.focus, self.scene.n - 1)
        self._match_shapes()
        self._place_cars()
        self.marks.draw()
        self.dynamic.draw()
        self._draw_ui()

    def _draw_ui(self) -> None:
        self._show_cards()
        self.menu.update()
        self.ui_batch.draw()
        if self.welcome.visible:
            self.top_batch.draw()

    def _place_cars(self) -> None:
        sc, i = self.shown(), self.focus
        # LiDAR of the focused car
        origin, ends = sc.beams(i)
        o, e = self.to_screen(origin), self.to_screen(ends)
        for line, hit, (ex, ey) in zip(self.beams, self.hits, e, strict=True):
            line.x, line.y, line.x2, line.y2 = o[0], o[1], ex, ey
            hit.position = (ex, ey)
        # cars, scaled so the image's opaque box matches the car's length and width
        _, _, bw, bh = self.box
        p = self.env.params
        screen = self.to_screen(np.column_stack([sc.x, sc.y]))
        for k, sprite in enumerate(self.cars):
            sprite.update(
                x=screen[k, 0],
                y=screen[k, 1],
                # the image faces up and sprites turn clockwise
                rotation=90 - math.degrees(sc.yaw[k] + self.camera.angle),
                scale_x=p.width * self.camera.scale / bw,
                scale_y=p.length * self.camera.scale / bh,
            )
            # the others are copies of the same driver, faded so the watched one stands out
            main = k == i
            sprite.opacity = 255 if main else 85
            sprite.color = (255, 255, 255) if main else (150, 165, 190)
        self.ring.visible = sc.n > 1
        self.ring.position = (float(screen[i, 0]), float(screen[i, 1]))
        self.ring.radius = float(0.75 * p.length * self.camera.scale + 4)

    # --- input ---

    # every event goes through the router: menu, then camera, then shortcuts (app/clicks.py)

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        self.router.dispatch("on_key_press", symbol, modifiers)

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        self.router.dispatch("on_mouse_press", x, y, button, modifiers)

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> None:
        self.router.dispatch("on_mouse_motion", x, y, dx, dy)
        self._update_cursor()

    def on_mouse_leave(self, x: int, y: int) -> None:
        self.router.dispatch("on_mouse_leave", x, y)
        self._update_cursor()

    def _update_cursor(self) -> None:
        over_control = self.menu.hovered is not None or (
            self.welcome.visible and self.welcome.over is not None
        )
        if over_control != self.hand_cursor:
            self.hand_cursor = over_control
            cursor = self.CURSOR_HAND if over_control else self.CURSOR_DEFAULT
            self.set_mouse_cursor(self.get_system_mouse_cursor(cursor))

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, mods: int) -> None:
        self.router.dispatch("on_mouse_drag", x, y, dx, dy, buttons, mods)

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> None:
        self.router.dispatch("on_mouse_release", x, y, button, modifiers)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> None:
        self.router.dispatch("on_mouse_scroll", x, y, scroll_x, scroll_y)

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self.camera.resize(width, height)
        if hasattr(self, "menu"):
            self._layout_ui(rebuild=True)  # the key hint shows or hides with the width

    def on_close(self) -> None:
        if self.training is not None:
            self.training.stop(wait=STOP_WAIT)  # let it save, so the run can be resumed
            self.training.kill()
        super().on_close()

    def frame(self) -> Image.Image:
        """The current window contents."""
        self.switch_to()
        self.on_draw()
        data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        raw = data.get_data("RGBA", data.width * 4)
        return Image.frombytes("RGBA", (data.width, data.height), raw).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )


class CameraControls:
    """Input layer: wheel zooms at the cursor, a drag on the world pans."""

    def __init__(self, viewer: Viewer) -> None:
        self.viewer = viewer

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> bool:
        self.viewer.pick_car(x, y)
        return True  # take the press so the drag that follows comes here

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, *_: int) -> None:
        self.viewer.camera.pan(dx, dy)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> bool:
        self.viewer.camera.zoom_at(1.15**scroll_y, x, y)
        return True


class Shortcuts:
    """Input layer: global keys, last in line."""

    def __init__(self, viewer: Viewer) -> None:
        self.viewer = viewer

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        v, key = self.viewer, pyglet.window.key
        actions = {
            key.P: lambda: v.set_paused(not v.paused),
            key.TAB: v.next_car,
            key.N: v.next_track,
            key.D: v.start_drawing,
            key.F: v.fit,
            key.C: lambda: v.follow(not v.camera.following),
            key.V: lambda: v.chase(not v.camera.chasing),
            key.ESCAPE: v.close,
        }
        if symbol not in actions:
            return False
        actions[symbol]()
        return True


def saved_track_files() -> list[Path]:
    return sorted(tracks_dir().glob("*.track.json"))


def saved_tracks() -> list[Track]:
    """Tracks in the tracks folder (drawn ones among them). Unreadable files are skipped."""
    found = []
    for path in saved_track_files():
        try:
            found.append(Track(TrackSpec.load(path)))
        except (OSError, ValueError, SettingsError) as e:
            print(f"skipping {path.name}: {e}")
    return found


def watch(
    policy: Path | None,
    cars: int = 1,
    seed: int = 0,
    screenshot: Path | None = None,
    after: float = 5.0,
    follow: bool = False,
    human: bool = False,
    train_settings: TrainSettings | None = None,
    run_settings: TrainSettings | None = None,
    replay: tuple[RunInfo, int] | None = None,
    welcome: bool | None = None,
    theme: str = DEFAULT,
) -> None:
    """Open the viewer. With `screenshot`, record for `after` seconds and close: a .gif gets
    the whole clip at 10 frames per second, any other file just the last frame.

    `run_settings` (the policy's run) gives the car, physics and reward weights it learned
    with; `replay` opens on that run's evaluation drive at the given transitions. The welcome
    screen shows when there's nothing to watch or drive yet, unless `welcome` says otherwise."""
    env_settings = EnvSettings(cars=cars)
    car = Car.builtin()
    if run_settings is not None:
        env_settings = run_settings.env.replace(cars=cars)
        car = Car.builtin(run_settings.car)
    tracks = TrackPool(4, seed=seed + 10_000).tracks  # the evaluation tracks
    tracks += saved_tracks()
    env = BatchedEnv(car, tracks[0], env_settings, seed=seed)
    agent = None
    if policy is not None:
        from sdc.drivers.load import load_player

        sac = run_settings.sac if run_settings is not None else None
        agent = load_player(policy, env.obs_size, env.context_size, sac)
    if welcome is None:
        welcome = agent is None and replay is None and not human
    viewer = Viewer(env, agent, tracks, human, train_settings, welcome=welcome, theme=theme)
    viewer.driver_name = policy.parent.name if policy is not None else ""
    if replay is not None:
        viewer.watch_recording(*replay)
    viewer.follow(follow)
    viewer.chase(human)
    if screenshot is not None:
        frames: list[Image.Image] = []
        gif = screenshot.suffix.lower() == ".gif"

        def capture(dt: float) -> None:
            image = viewer.frame().convert("RGB")
            frames.append(image.resize((image.width // 2, image.height // 2)) if gif else image)

        def finish(dt: float) -> None:
            capture(0)
            if gif:
                frames[0].save(
                    screenshot, save_all=True, append_images=frames[1:], duration=100, loop=0
                )
            else:
                frames[-1].save(screenshot)
            viewer.close()
            pyglet.app.exit()

        if gif:
            pyglet.clock.schedule_interval(capture, 0.1)
        pyglet.clock.schedule_once(finish, after)
    pyglet.app.run()
