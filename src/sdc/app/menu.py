"""The bar along the bottom. From left to right it reads like a sentence: this driver, in this
car, on this track: watch it, drive yourself, or train a new one. At the right end are pause,
speed and view, which work at once, whatever panel is open.

Each button opens its panel above the bar, one at a time. The first three show what is picked.
Number keys 1..n open the panels too, H the help; Esc or a click outside closes the open one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sdc.app.fields import DropList, NameBox, Pick
from sdc.app.layout import Box, Panel
from sdc.app.widgets import GAP, PAD, ROW, PickButton, Rect, TabButton, Widget

# pyglet.window.key._1, H, ESCAPE, BACKSPACE, RETURN and the number pad's ENTER
KEY_1, KEY_H, KEY_ESCAPE, KEY_BACKSPACE = 0x31, 0x68, 0xFF1B, 0xFF08
KEYS_ENTER = (0xFF0D, 0xFF8D)
PANEL_MIN_WIDTH, PANEL_TALLEST = 300, 520  # points; what doesn't fit scrolls
ON_TOP = 100  # drawing order of a drop-down list
APART = 28  # points


@dataclass
class Tab:
    name: str
    body: Widget
    update: Callable[[], None] | None = None  # called every frame while the panel is open
    title: str = ""  # the panel's title, when it should say more than the tab
    about: str = ""  # one line under the title
    right: bool = False  # sits at the right end of the bar, apart from the modes
    icon: str = ""  # see app/icons.py
    icon_only: bool = False  # the bar shows just the icon
    picked: Callable[[], str] | None = None  # what is picked here, shown in the bar
    on_open: Callable[[], None] | None = None  # when its button is clicked, before it opens
    current: Callable[[], bool] | None = None  # whether this is what we're doing now


@dataclass
class Control:
    """A button in the bar that does something at once, and shows how things are now."""

    name: str
    value: Callable[[], str]
    on_click: Callable[[], None]
    icon: Callable[[], str]
    lit: Callable[[], bool] = lambda: False


class Bar(Widget):
    """The tabs: modes packed from the left, the rest from the right. When they don't fit,
    the ones on the right lose their words, then what is picked on the left."""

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
        for button in self.buttons:
            button.compact = False
        for side in (True, False):
            if self.measure(ui)[0] + 2 * APART * ui > w:
                for button, on_right in zip(self.buttons, self.right, strict=True):
                    if on_right == side and isinstance(button, PickButton):
                        button.compact = True
        left, right = x, x + w
        was_pick = False
        for button, on_right in zip(self.buttons, self.right, strict=True):
            bw = button.measure(ui)[0]
            if on_right:
                right -= bw
                button.place(right, y, bw, h, ui)
            else:
                is_pick = isinstance(button, PickButton)
                if was_pick and not is_pick:  # some room between picking and doing
                    left += APART * ui
                was_pick = is_pick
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
    def __init__(self, tabs: list[Tab], controls: Sequence[Control] = ()) -> None:
        self.tabs, self.controls = tabs, list(controls)
        self.buttons = [self._button(i, t) for i, t in enumerate(tabs)]
        self.control_buttons = [PickButton(c.name, c.on_click, c.icon()) for c in self.controls]
        for control, button in zip(self.controls, self.control_buttons, strict=True):
            button.set_value(control.value())
        on_right = [t.right for t in tabs] + [True] * len(self.controls)
        # the bar fills its right end inwards, so the last control goes in first
        self.strip = Bar([*self.buttons, *reversed(self.control_buttons)], on_right)
        self.bar = Box(self.strip)
        self.panels = [
            Panel(t.title or t.name, t.body, on_close=self.close, subtitle=t.about) for t in tabs
        ]
        self.open: int | None = None
        self.pressed: Widget | None = None
        self.hovered: Widget | None = None
        self.mouse = (-1.0, -1.0)
        self.updated = time.perf_counter()
        self.size, self.ui = (0.0, 0.0), 1.0
        self.pixel_ratio = 1.0  # framebuffer pixels per window pixel, for clipping panels
        self.keep_clear: Rect | None = None  # the bar at the top: panels stay under it
        # while this says so the open panel stays: clicks outside it and Esc go to the world,
        # e.g. the track tools while drawing
        self.pinned: Callable[[], bool] = lambda: False
        self.list: DropList | None = None  # the one that is open
        self.typing: NameBox | None = None  # where the keys go
        self.batch: Any = None
        self.group: Any = None

    # --- a drop-down list ---

    def drop_list(self, pick: Pick) -> None:
        def picked(index: int) -> None:
            self.close_list()
            pick.choose(index)

        self.list = DropList(pick, picked)
        self.list.scroll.ratio = lambda: self.pixel_ratio
        self.list.open_at(self.height(), self.size[1], self.ui)
        pick.set_busy(True)
        if self.batch is not None:
            from pyglet import graphics

            self.list.build(self.batch, graphics.Group(ON_TOP, self.group))

    def close_list(self) -> None:
        if self.list is not None:
            self.list.pick.set_busy(False)
            self.list.delete()
        self.list = None

    def start_typing(self, box: NameBox) -> None:
        self.typing = box
        box.set_busy(True)

    def stop_typing(self) -> None:
        if self.typing is not None:
            self.typing.set_busy(False)
        self.typing = None

    def _button(self, i: int, tab: Tab) -> TabButton:
        def click() -> None:
            if tab.on_open is not None and self.open != i:
                tab.on_open()  # it opens the panel itself if it can
            else:
                self.toggle(i)

        if tab.picked is not None:
            button = PickButton(tab.name, click, tab.icon)
            button.set_value(tab.picked())
            return button
        return TabButton("" if tab.icon_only else tab.name, click, tab.icon)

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
        self.stop_typing()
        if self.panel is not None:
            self.panel.delete()
        self.open = None if self.open == index else index
        for i, button in enumerate(self.buttons):
            button.active = i == self.open
            button.refresh()
        self.refresh_panel()

    def refresh_panel(self) -> None:
        """Lay the open panel out again, e.g. after a section in it unfolded."""
        self.close_list()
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
        top = self.keep_clear.y if self.keep_clear is not None else height
        h = min(h, PANEL_TALLEST * ui, top - bar_h - 2 * GAP * ui)
        panel.pixel_ratio = self.pixel_ratio
        tab = self.buttons[self.open or 0].rect
        x = min(max(tab.x, PAD * ui), width - w - PAD * ui)
        y = bar_h + GAP * ui
        if self.pinned():  # out of the way of whatever it's pinned for, in the top right
            x, y = width - w - PAD * ui, height - h - PAD * ui
        panel.place(x, y, w, h, ui)

    def build(self, batch: Any, group: Any) -> None:
        self.batch, self.group = batch, group
        self.bar.build(batch, group)
        if self.panel is not None:
            self.panel.build(batch, group)

    def delete(self) -> None:
        self.close_list()
        self.bar.delete()
        if self.panel is not None:
            self.panel.delete()

    def update(self) -> None:
        now = time.perf_counter()
        dt, self.updated = min(now - self.updated, 0.1), now
        if self.list is not None and self.list.scroll.glide(dt):
            self.on_mouse_motion(*self.mouse)
        if self.panel is not None and self.panel.glide(dt):
            self.on_mouse_motion(*self.mouse)  # something else is under the mouse now
        self._update_bar()
        if self.open is not None and (update := self.tabs[self.open].update) is not None:
            update()

    def _update_bar(self) -> None:
        moved = False
        for tab, button in zip(self.tabs, self.buttons, strict=True):
            if tab.picked is not None and isinstance(button, PickButton):
                moved |= button.set_value(tab.picked())
            if tab.current is not None and button.current != tab.current():
                button.current = tab.current()
                button.refresh()
        for control, button in zip(self.controls, self.control_buttons, strict=True):
            now = (control.value(), control.icon(), control.lit())
            if now != (button.text, button.icon, button.current):
                moved |= button.set_value(now[0])
                _, button.icon, button.current = now
                button.refresh()
        if moved and self.bar.built:  # a longer name moves the buttons after it
            self.layout(*self.size, self.ui)
            for button in self.strip.buttons:
                button.refresh()

    # --- input layer ---

    def on_text(self, text: str) -> bool:
        if self.typing is not None:
            self.typing.type(text)
        return self.typing is not None

    def on_text_motion(self, motion: int) -> bool:
        if self.typing is not None and motion == KEY_BACKSPACE:
            self.typing.erase()
        return self.typing is not None

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        if self.typing is not None:  # every key is for the box
            done = self.typing.on_done
            if symbol in (KEY_ESCAPE, *KEYS_ENTER):
                self.stop_typing()
            if symbol in KEYS_ENTER:
                done()
            return True
        if symbol == KEY_ESCAPE and self.list is not None:
            self.close_list()
            return True
        if KEY_1 <= symbol < KEY_1 + len(self.tabs):
            self.buttons[symbol - KEY_1].press(0, 0)
            return True
        if symbol == KEY_H and "Help" in [t.name for t in self.tabs]:
            self.toggle(self.index("Help"))
            return True
        if symbol == KEY_ESCAPE and self.open is not None and not self.pinned():
            self.close()
            return True
        return False

    def widget_at(self, x: float, y: float) -> Widget | None:
        for area in (self.list, self.bar, self.panel):
            if area is not None and area.rect.contains(x, y):
                found = area.hit(x, y)
                return found if found is not None and found.interactive else None
        return None

    def on_mouse_motion(self, x: float, y: float, *_: Any) -> bool:
        self.mouse = (x, y)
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
        if self.list is not None and self.list.rect.contains(x, y):
            self.list.scroll.glide_by(-scroll_y * 2 * ROW * self.ui)
            return True
        self.close_list()  # its line moves away from under it
        panel = self.panel
        if panel is None or not panel.rect.contains(x, y):
            return False
        panel.scroll_at(x, y, -scroll_y * 2 * ROW * self.ui)
        return True  # a scroll over a panel never zooms the world behind it

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int) -> bool:
        self.stop_typing()
        if self.list is not None and not self.list.rect.contains(x, y):
            self.close_list()  # that's all this click does
            return True
        panel = self.panel
        for area in (self.list, self.bar, panel):
            if area is not None and area.rect.contains(x, y):
                self.pressed = area.hit(x, y)
                if self.pressed is not None:
                    self.pressed.set_state(pressed=True)
                    self.pressed.press(x, y)
                    if isinstance(self.pressed, Pick):
                        self.drop_list(self.pressed)
                    elif isinstance(self.pressed, NameBox):
                        self.start_typing(self.pressed)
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
