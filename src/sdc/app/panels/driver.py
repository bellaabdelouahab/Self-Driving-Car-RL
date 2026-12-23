"""Driver: every trained driver on this computer. Click one and it takes the wheel."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from sdc.app.layout import Column, Row
from sdc.app.menu import Tab
from sdc.app.panels.common import more, note
from sdc.app.widgets import DIM, Button, Label, Spacer
from sdc.paths import runs_dir
from sdc.training.library import RunInfo, list_runs

if TYPE_CHECKING:
    from sdc.app.window import Window

ABOUT = {
    "racer": "the fastest, but only on good tyres",
    "quick": "fast on any track: draw it a sharp corner",
    "drifter": "slides through corners: draw it a square",
    "all-rounder": "drives a changed car well: try the Car panel",
    "adaptive": "feels its grip: lower it in the Car panel",
    "steady": "slower, and hardly ever crashes",
}


def laps_per_minute(run: RunInfo) -> str:
    """Its best exam, the same way for every driver however long its exams were."""
    if not run.best:
        return "not tested"
    settings = json.loads((run.folder / "settings.json").read_text())
    env = settings.get("env", {})
    seconds = settings.get("eval_seconds") or env.get("episode_seconds") or 60.0
    return f"{run.best['laps'] * 60 / seconds:.1f} laps/min"


class DriverList(Column):
    """A button per driver, the one at the wheel in colour."""

    def __init__(self, w: Window) -> None:
        super().__init__()
        self.w = w
        self.runs: list[RunInfo] = []
        self.looked = 0.0
        self.look()

    def look(self) -> bool:
        """Look for new drivers, say from training. True if the list changed."""
        self.looked = time.monotonic()
        found = [r for r in list_runs(runs_dir()) if r.has_driver]
        if [r.name for r in found] == [r.name for r in self.runs]:
            return False
        self.delete()
        self.runs = found
        self.items = [Button(r.name, self._picker(r), laps_per_minute(r)) for r in found]
        return True

    def _picker(self, run: RunInfo) -> Callable[[], None]:
        return lambda: self.w.pick_driver(run)

    def picked(self) -> RunInfo | None:
        name = self.w.loader.name or self.w.driver_name
        return next((r for r in self.runs if r.name == name), None)

    def mark(self) -> None:
        run = self.picked()
        for r, button in zip(self.runs, self.items, strict=True):
            if isinstance(button, Button) and button.active != (r is run):
                button.active = r is run
                button.refresh()


def driver_tab(w: Window) -> Tab:
    drivers = DriverList(w)
    about = note(46)
    replay_at = {"index": 0}

    def replay(step: int | None) -> Callable[[], None]:
        """The best recorded exam of the driver, or the one before or after it."""

        def go() -> None:
            run = drivers.picked()
            recorded = run.recorded() if run else []
            if run is None or not recorded:
                w.driver_status = "no recorded drives for this driver"
                return
            best = run.best_recording()
            at = recorded.index(best) if step is None and best else replay_at["index"] + (step or 0)
            replay_at["index"] = at % len(recorded)
            w.watch_recording(run, recorded[replay_at["index"]])

        return go

    def update() -> None:
        if time.monotonic() - drivers.looked > 1 and drivers.look():
            w.menu_changed()
        drivers.mark()
        run = drivers.picked()
        if w.driver_status:
            about.text = w.driver_status
        elif w.playback is not None:
            about.text = "replaying one of its exams"
        elif not drivers.runs:
            about.text = "no trained drivers yet: make one with Train"
        elif run is None:
            about.text = "click one to put it at the wheel"
        else:
            about.text = ABOUT.get(run.name, "one of yours")

    def picked() -> str:
        if w.loader.name:
            return "loading..."
        return w.driver_name or "none yet"

    body = Column(
        drivers,
        about,
        Spacer(),
        Button("Train a new one", w.train, icon="train"),
        more(
            w,
            Column(
                Label("Watch the exams it took while it learned", DIM),
                Row(Button("Its best one", replay(None)), Button("Back to live", w.stop_playback)),
                Row(
                    Button("Earlier", replay(-1), icon="left"),
                    Button("Later", replay(1), icon="right"),
                ),
            ),
        ),
    )
    return Tab("Driver", body, update, "Who drives", "scores are from tracks it never saw",
               icon="driver", picked=picked)  # fmt: skip
