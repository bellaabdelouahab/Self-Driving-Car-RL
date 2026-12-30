"""A setting that takes one line: the name on the left, what is picked in a box on the right.

A click on a `Pick` drops down its list; the menu does the opening (menu.py)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from sdc.app import icons
from sdc.app.layout import Column
from sdc.app.scrolling import ScrollBox
from sdc.app.widgets import (
    ACCENT,
    EDGE,
    FAINT,
    FONT,
    GAP,
    PAD,
    RADIUS,
    ROW,
    TEXT,
    Color,
    FlatButton,
    Rect,
    Widget,
    _fit,
    text_width,
)

BOX = 0.55  # share of the line the box takes
LIST: Color = (30, 33, 39, 255)
ROWS_SHOWN = 6.5  # of a drop-down list; half a row shows that there are more


class Field(Widget):
    """The line itself."""

    interactive = True

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text
        self.busy = False  # its list is open

    def shown(self) -> str:
        return ""

    def widest(self) -> str:
        return self.shown()

    def measure(self, ui: float) -> tuple[float, float]:
        name = text_width(self.text, ui) + GAP * ui
        box = text_width(self.widest(), ui) + 3.5 * PAD * ui
        return max(name + box, box / BOX), ROW * ui

    def box(self) -> Rect:
        r = self.rect
        return Rect(r.x + r.w * (1 - BOX), r.y, r.w * BOX, r.h)

    def make(self) -> None:
        self._label()
        self._rect(ACCENT, radius=RADIUS * self.ui)  # the edge, while it's busy
        self._rect(self.face_color(), order=1, radius=RADIUS * self.ui)
        self._label()

    def refresh(self) -> None:
        if not self.built:
            return
        name, edge, face, value = self.shapes[:4]
        r, box, ui = self.rect, self.box(), self.ui
        name.text, name.font_size = self.text, FONT * ui
        name.position = (r.x, r.y + r.h / 2, 0)
        _fit(edge, box)
        _fit(face, box, inset=1.5 * ui if self.busy else 0)
        edge.visible, face.color = self.busy, self.face_color()
        value.text, value.font_size = self.shown(), FONT * ui
        value.position = (box.x + PAD * ui, r.y + r.h / 2, 0)

    def set_busy(self, on: bool) -> None:
        self.busy = on
        self.refresh()


class Pick(Field):
    """One of a few options, from a list that drops down."""

    def __init__(
        self,
        text: str,
        options: Sequence[str],
        index: int = 0,
        on_change: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(text)
        self.options, self.index, self.on_change = list(options), index, on_change
        self.arrow: list[Any] = []

    def shown(self) -> str:
        return self.options[self.index] if self.index >= 0 else "-"

    def widest(self) -> str:
        return max(self.options, key=len) + "  "  # and the arrow

    def set(self, index: int) -> None:
        """Show `index` as picked, without reporting it (it may have changed elsewhere)."""
        if index != self.index:
            self.index = index
            self.refresh()

    def offer(self, options: Sequence[str], index: int) -> bool:
        """Show other options. True if that needs the panel laid out again."""
        if list(options) == self.options:
            self.set(index)
            return False
        self.options, self.index = list(options), index
        return True

    def choose(self, index: int) -> None:
        self.set(index)
        if self.on_change is not None:
            self.on_change(index)

    def refresh(self) -> None:
        super().refresh()
        self._drop_arrow()
        if self.built:
            box, size = self.box(), 0.5 * ROW * self.ui
            x, y = box.x + box.w - PAD * self.ui - size / 2, box.y + box.h / 2
            color = ACCENT if self.busy else FAINT
            self.arrow = icons.draw("down", x, y, size, color, self.batch, self._group(3))

    def _drop_arrow(self) -> None:
        for shape in self.arrow:
            shape.delete()
        self.arrow = []

    def delete(self) -> None:
        self._drop_arrow()
        super().delete()


class NameBox(Field):
    """Click it and type a name. The menu passes the keys on while `busy`."""

    def __init__(self, longest: int, on_done: Callable[[], None]) -> None:
        super().__init__("")
        self.longest, self.on_done = longest, on_done
        self.value = ""

    def box(self) -> Rect:
        return self.rect

    def measure(self, ui: float) -> tuple[float, float]:
        return text_width("m" * self.longest, ui) + 2 * PAD * ui, 1.2 * ROW * ui

    def shown(self) -> str:
        if self.busy:
            return self.value + "|"
        return self.value or "click to type a name"

    def type(self, text: str) -> None:
        self.value = (self.value + "".join(c for c in text if c.isprintable()))[: self.longest]
        self.refresh()

    def erase(self) -> None:
        self.value = self.value[:-1]
        self.refresh()


class Option(FlatButton):
    """A line in a drop-down list."""

    def text_color(self) -> Color:
        return ACCENT if self.active else TEXT

    def base_color(self) -> Color:
        return self.face_color(LIST)

    def refresh(self) -> None:
        super().refresh()
        if self.built:
            self.shapes[1].x = self.rect.x + PAD * self.ui


class DropList(Widget):
    """The list of a `Pick`, over everything else: under its box, or above it if there's no
    room below."""

    def __init__(self, pick: Pick, on_pick: Callable[[int], None]) -> None:
        super().__init__()
        self.pick = pick
        self.options = [
            Option(text, self._picker(i, on_pick)) for i, text in enumerate(pick.options)
        ]
        for i, option in enumerate(self.options):
            option.active = i == pick.index
        self.scroll = ScrollBox(Column(*self.options, gap=0), tall=ROWS_SHOWN * ROW)

    @staticmethod
    def _picker(i: int, on_pick: Callable[[int], None]) -> Callable[[], None]:
        return lambda: on_pick(i)

    def children(self) -> Sequence[Widget]:
        return (self.scroll,)

    def open_at(self, bottom: float, top: float, ui: float) -> None:
        """`bottom` and `top` are how far it may reach."""
        box, pad = self.pick.box(), 4 * ui
        h = self.scroll.measure(ui)[1] + 2 * pad
        y = box.y - h - 2 * ui
        if y < bottom:
            y = min(box.y + box.h + 2 * ui, top - h)
        self.place(box.x, y, box.w, h, ui)
        self.scroll.place(box.x + pad, y + pad, box.w - 2 * pad, h - 2 * pad, ui)

    def make(self) -> None:
        self._rect(EDGE, order=-2, radius=RADIUS * self.ui)
        self._rect(LIST, order=-1, radius=RADIUS * self.ui)

    def refresh(self) -> None:
        if self.built:
            edge, face = self.shapes
            _fit(edge, self.rect)
            _fit(face, self.rect, inset=max(self.ui, 1))
