"""The panels that open above the bottom bar, one file each. They only show things and call the
window's methods; what those do is in app/window.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.menu import Tab
from sdc.app.panels.car import car_tab
from sdc.app.panels.common import controls
from sdc.app.panels.drive import drive_tab
from sdc.app.panels.driver import driver_tab
from sdc.app.panels.settings import help_tab, settings_tab
from sdc.app.panels.track import track_tab
from sdc.app.panels.train import GOALS, goal_name, train_tab
from sdc.app.panels.watch import watch_tab

if TYPE_CHECKING:
    from sdc.app.window import Window

__all__ = ["GOALS", "all_tabs", "controls", "goal_name"]


def all_tabs(w: Window) -> list[Tab]:
    """In the order of the bar: first what you pick, then what you do."""
    return [
        driver_tab(w),
        car_tab(w),
        track_tab(w),
        watch_tab(w),
        drive_tab(w),
        train_tab(w),
        settings_tab(w),
        help_tab(w),
    ]
