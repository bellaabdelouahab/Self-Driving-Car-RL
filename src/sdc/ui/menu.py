"""The bottom menu: a row of modes, each opening its panel above it (design 12.3).

One panel is open at a time. Number keys 1..n toggle the panels (they're not shown: the bar is
for people who click), H the help panel; Esc or a click outside closes the open one. It's an
input layer (see ui/input.py) and doesn't import pyglet's window, so it
can be tested without a display.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from sdc.ui.widgets import (
    GAP,
    PAD,
    ROW,
    Box,
    Panel,
    Rect,
    TabButton,
    Widget,
)

KEY_1, KEY_H, KEY_ESCAPE = 0x31, 0x68, 0xFF1B  # pyglet.window.key._1, H and ESCAPE
PANEL_MIN_WIDTH = 300  # points


@dataclass
class Tab:
    name: str
    body: Widget
    update: Callable[[], None] | None = None  # called every frame while the panel is open
    title: str = ""  # the panel's title, when it should say more than the tab
    about: str = ""  # one line under the title
    right: bool = False  # sits at the right end of the bar, apart from the modes
    icon: str = ""  # see ui/icons.py
    icon_only: bool = False  # the bar shows just the icon


class Bar(Widget):
    """The tabs: modes packed from the left, the rest from the right."""

    def __init__(self, buttons: Sequence[TabButton], right: Sequence[bool]) -> None:
        super().__init__()
        self.buttons, self.right = list(buttons), list(right)

    def children(self) -> Sequence[Widget]:
        return self.buttons

    def measure(self, ui: float) -> tuple[float, float]:
        sizes = [b.measure(ui) for b in self.buttons]
        return sum(w for w, _ in sizes), max(h for _, h in sizes)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        left, right = x, x + w
        for button, on_right in zip(self.buttons, self.right, strict=True):
            bw = button.measure(ui)[0]
            if on_right:
                right -= bw
                button.place(right, y, bw, h, ui)
            else:
                button.place(left, y, bw, h, ui)
                left += bw

    def gap(self) -> tuple[float, float]:
        """The free stretch between the left and right tabs."""
        lefts = [b.rect for b, r in zip(self.buttons, self.right, strict=True) if not r]
        rights = [b.rect for b, r in zip(self.buttons, self.right, strict=True) if r]
        start = max((r.x + r.w for r in lefts), default=self.rect.x)
        end = min((r.x for r in rights), default=self.rect.x + self.rect.w)
        return start, end


class BottomMenu:
    def __init__(self, tabs: list[Tab]) -> None:
        self.tabs = tabs
        self.buttons = [
            TabButton("" if t.icon_only else t.name, partial(self.toggle, i), t.icon)
            for i, t in enumerate(tabs)
        ]
        self.strip = Bar(self.buttons, [t.right for t in tabs])
        self.bar = Box(self.strip)
        self.panels = [
            Panel(t.title or t.name, t.body, on_close=self.close, subtitle=t.about) for t in tabs
        ]
        self.open: int | None = None
        self.pressed: Widget | None = None
        self.hovered: Widget | None = None
        self.size, self.ui = (0.0, 0.0), 1.0
        self.pixel_ratio = 1.0  # framebuffer pixels per window pixel, for clipping panels
        self.keep_clear: Rect | None = None  # e.g. the HUD: a tall panel moves aside for it
        # while this says so the open panel stays: clicks outside it and Esc go to the world,
        # e.g. the track tools while drawing
        self.pinned: Callable[[], bool] = lambda: False
        self.batch: Any = None
        self.group: Any = None

    @property
    def panel(self) -> Panel | None:
        return None if self.open is None else self.panels[self.open]

    def index(self, name: str) -> int:
        return [t.name for t in self.tabs].index(name)

    def show(self, name: str) -> None:
        """Open the panel called `name`, or leave it open if it already is."""
        if self.open != self.index(name):
            self.toggle(self.index(name))

    def toggle(self, index: int) -> None:
        if self.panel is not None:
            self.panel.delete()
        self.open = None if self.open == index else index
        for i, button in enumerate(self.buttons):
            button.active = i == self.open
            button.refresh()
        self.refresh_panel()

    def refresh_panel(self) -> None:
        """Lay the open panel out again, e.g. after a section in it unfolded."""
        if self.panel is not None:
            self.panel.delete()
        self.layout(*self.size, self.ui)
        if self.panel is not None and self.batch is not None:
            self.panel.build(self.batch, self.group)

    def close(self) -> None:
        if self.open is not None:
            self.toggle(self.open)

    def height(self) -> float:
        return self.bar.measure(self.ui)[1]

    def layout(self, width: float, height: float, ui: float) -> None:
        self.size, self.ui = (width, height), ui
        bar_h = self.bar.measure(ui)[1]
        self.bar.place(0, 0, width, bar_h, ui)
        panel = self.panel
        if panel is None:
            return
        w, h = panel.measure(ui)
        w = min(max(w, PANEL_MIN_WIDTH * ui), width - 2 * PAD * ui)
        h = min(h, height - bar_h - 2 * GAP * ui)
        panel.pixel_ratio = self.pixel_ratio
        tab = self.buttons[self.open or 0].rect
        x = min(max(tab.x, PAD * ui), width - w - PAD * ui)
        y = bar_h + GAP * ui
        clear = self.keep_clear
        if clear is not None and y + h > clear.y and x < clear.x + clear.w and clear.x < x + w:
            x = max(x, min(clear.x + clear.w + GAP * ui, width - w - PAD * ui))
        if self.pinned():  # out of the way of whatever it's pinned for, in the top right
            x, y = width - w - PAD * ui, height - h - PAD * ui
        panel.place(x, y, w, h, ui)

    def build(self, batch: Any, group: Any) -> None:
        self.batch, self.group = batch, group
        self.bar.build(batch, group)
        if self.panel is not None:
            self.panel.build(batch, group)

    def delete(self) -> None:
        self.bar.delete()
        if self.panel is not None:
            self.panel.delete()

    def update(self) -> None:
        if self.open is not None and (update := self.tabs[self.open].update) is not None:
            update()

    # --- input layer ---

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        if KEY_1 <= symbol < KEY_1 + len(self.tabs):
            self.toggle(symbol - KEY_1)
            return True
        if symbol == KEY_H and "Help" in [t.name for t in self.tabs]:
            self.toggle(self.index("Help"))
            return True
        if symbol == KEY_ESCAPE and self.open is not None and not self.pinned():
            self.close()
            return True
        return False

    def widget_at(self, x: float, y: float) -> Widget | None:
        for area in (self.bar, self.panel):
            if area is not None and area.rect.contains(x, y):
                found = area.hit(x, y)
                return found if found is not None and found.interactive else None
        return None

    def on_mouse_motion(self, x: float, y: float, *_: Any) -> bool:
        found = self.widget_at(x, y)
        if found is not self.hovered:
            if self.hovered is not None:
                self.hovered.set_state(hovered=False)
            if found is not None:
                found.set_state(hovered=True)
            self.hovered = found
        return False  # motion is everyone's: the camera may want it too

    def on_mouse_leave(self, *_: Any) -> bool:
        return self.on_mouse_motion(-1.0, -1.0)

    def on_mouse_scroll(self, x: float, y: float, scroll_x: float, scroll_y: float) -> bool:
        panel = self.panel
        if panel is None or not panel.rect.contains(x, y):
            return False
        panel.scroll_by(-scroll_y * 3 * ROW * self.ui)
        return True  # a scroll over a panel never zooms the world behind it

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int) -> bool:
        panel = self.panel
        for area in (self.bar, panel):
            if area is not None and area.rect.contains(x, y):
                self.pressed = area.hit(x, y)
                if self.pressed is not None:
                    self.pressed.set_state(pressed=True)
                    self.pressed.press(x, y)
                return True
        if panel is not None and not self.pinned():
            self.close()  # a click outside closes the panel, and that's all it does
            return True
        return False

    def on_mouse_drag(self, x: float, y: float, *_: Any) -> None:
        if self.pressed is not None:
            self.pressed.drag(x, y)

    def on_mouse_release(self, *_: Any) -> None:
        if self.pressed is not None:
            self.pressed.set_state(pressed=False)
        self.pressed = None
