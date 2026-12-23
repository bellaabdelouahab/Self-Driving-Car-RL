"""Opens the window with whatever the command line asked for."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pyglet
from PIL import Image

from sdc.app.themes import DEFAULT
from sdc.app.window import Window, saved_track_files
from sdc.settings import SettingsError
from sdc.simulator.car import Car
from sdc.simulator.env import BatchedEnv
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track, TrackSpec
from sdc.training.library import RunInfo

if TYPE_CHECKING:
    from sdc.training.settings import TrainSettings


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
    """Open the window. `run_settings` (the policy's run) gives the car, physics and reward
    weights it learned with; `replay` opens on that run's exam at the given transitions. The
    welcome screen shows when there's nothing to watch or drive yet, unless `welcome` says
    otherwise. With `screenshot`, a picture or .gif is saved after some seconds and it closes."""
    settings, car = EnvSettings(cars=cars), Car.builtin()
    if run_settings is not None:
        settings, car = run_settings.env.replace(cars=cars), Car.builtin(run_settings.car)
    tracks = TrackPool(4, seed=seed + 10_000).tracks + saved_tracks()  # first the exam tracks
    env = BatchedEnv(car, tracks[0], settings, seed=seed)
    agent = None
    if policy is not None:
        from sdc.drivers.load import load_player

        sac = run_settings.sac if run_settings is not None else None
        agent = load_player(policy, env.obs_size, env.context_size, sac)
    if welcome is None:
        welcome = agent is None and replay is None and not human
    window = Window(env, agent, tracks, human, train_settings, welcome=welcome, theme=theme)
    window.driver_name = policy.parent.name if policy is not None else ""
    if replay is not None:
        window.watch_recording(*replay)
    window.follow(follow)
    window.chase(human)
    if screenshot is not None:
        save_picture(window, screenshot, after)
    pyglet.app.run()


def save_picture(window: Window, path: Path, after: float) -> None:
    """After `after` seconds, save what the window shows and close it. A .gif gets all of it,
    ten pictures a second."""
    clip: list[Image.Image] = []

    def film(dt: float) -> None:
        picture = window.picture().convert("RGB")
        clip.append(picture.resize((picture.width // 2, picture.height // 2)))

    def finish(dt: float) -> None:
        if clip:
            clip[0].save(path, save_all=True, append_images=clip[1:], duration=100, loop=0)
        else:
            window.picture().convert("RGB").save(path)
        window.close()
        pyglet.app.exit()

    if path.suffix.lower() == ".gif":
        pyglet.clock.schedule_interval(film, 0.1)
    pyglet.clock.schedule_once(finish, after)
