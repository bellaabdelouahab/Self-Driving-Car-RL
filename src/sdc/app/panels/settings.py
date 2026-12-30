"""Settings and the list of keys, the two icons at the right of the bar."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sdc.app.fields import Pick
from sdc.app.layout import Column, Row
from sdc.app.menu import Tab
from sdc.app.widgets import DIM, GAP, TEXT, Label

if TYPE_CHECKING:
    from sdc.app.window import Window

TEXT_SIZES = (0.75, 1.0, 1.25, 1.5, 2.0)
KEYS = [
    ("Arrows", "steer and drive"),
    ("Space", "handbrake"),
    ("P", "pause"),
    ("F", "show the whole track"),
    ("C", "follow the car"),
    ("V", "view from behind the car"),
    ("S", "show or hide the sensors"),
    ("Tab", "next car"),
    ("N", "next track"),
    ("D", "draw a track"),
    ("1 - 6", "the buttons of the bar, left to right"),
    ("H", "this list"),
    ("Esc", "close a panel, or quit"),
]


def settings_tab(w: Window) -> Tab:
    size = Pick(
        "Text size",
        [f"{s:.0%}" for s in TEXT_SIZES],
        TEXT_SIZES.index(w.ui_setting),
        lambda i: w.set_ui_scale(TEXT_SIZES[i]),
    )
    body = Column(size)
    return Tab("Settings", body, right=True, icon="settings", icon_only=True)


def help_tab(w: Window) -> Tab:
    keys = Label("\n".join(k for k, _ in KEYS), TEXT, bold=True)
    what = Label("\n".join(what for _, what in KEYS), DIM)
    body = Column(Row(keys, what, gap=2 * GAP, stretch=False))
    return Tab("Help", body, title="Keyboard", right=True, icon="help", icon_only=True)
