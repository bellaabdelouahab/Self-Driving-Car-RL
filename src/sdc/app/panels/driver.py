"""Driver: every trained driver on this computer. Click one and it takes the wheel."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from sdc.app.driver_card import BUILTIN, HEIGHT, DriverCard, title
from sdc.app.layout import Column, Row
from sdc.app.menu import Tab
from sdc.app.panels.common import more, note
from sdc.app.scrolling import ScrollBox
from sdc.app.widgets import DIM, GAP, Button, Label, Spacer
from sdc.paths import runs_dir
from sdc.training.library import RunInfo, list_runs

if TYPE_CHECKING:
    from sdc.app.window import Window

ORDER = ["quick", *(name for name in BUILTIN if name != "quick")]  # the best one first


class DriverList(Column):
    """A card per driver: the built-in ones first, then yours."""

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
        found.sort(key=lambda r: ORDER.index(r.name) if r.name in ORDER else len(ORDER))
        if [r.name for r in found] == [r.name for r in self.runs]:
            return False
        self.delete()
        self.runs = found
        self.items = [DriverCard(r, self._picker(r)) for r in found]
        return True

    def _picker(self, run: RunInfo) -> Callable[[], None]:
        return lambda: self.w.pick_driver(run)

    def picked(self) -> RunInfo | None:
        name = self.w.loader.name or self.w.driver_name
        return next((r for r in self.runs if r.name == name), None)

    def mark(self) -> DriverCard | None:
        """Colour the driver at the wheel. Returns its card if that's a new one."""
        run, new = self.picked(), None
        for r, button in zip(self.runs, self.items, strict=True):
            if isinstance(button, DriverCard) and button.active != (r is run):
                button.active = r is run
                button.refresh()
                new = button if button.active else new
        return new


def driver_tab(w: Window) -> Tab:
    drivers = DriverList(w)
    shown = ScrollBox(drivers, tall=5.5 * (HEIGHT + GAP))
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
        if (card := drivers.mark()) is not None:
            shown.reveal(card)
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
            about.text = f"{title(run.name)} is at the wheel"

    def picked() -> str:
        if w.loader.name:
            return "loading..."
        return title(w.driver_name) or "none yet"

    body = Column(
        shown,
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
    return Tab("Driver", body, update, "Who drives", "more dots is better",
               icon="driver", picked=picked)  # fmt: skip
