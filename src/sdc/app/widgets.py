"""A small widget kit on pyglet shapes and labels.

Sizes are written in logical points and multiplied by the UI scale. Each widget keeps its own
rectangle in window pixels, so drawing and hit-testing use the same numbers. Layout and events
work without a window (that's how the tests run); shapes only exist after `build`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

PAD, GAP, ROW, FONT, RADIUS = 10, 7, 26, 10, 6  # points
SMALL, TITLE = 0.85 * FONT, 1.3 * FONT  # the type scale: small, body (FONT), title
Color = tuple[int, int, int, int]
TEXT: Color = (234, 235, 238, 255)
DIM: Color = (146, 151, 160, 255)
FAINT: Color = (104, 109, 119, 255)  # keyboard hints
PANEL: Color = (21, 23, 27, 238)
EDGE: Color = (46, 50, 58, 255)  # thin outline around panels
FACE: Color = (42, 46, 53, 255)
HOVER: Color = (56, 61, 70, 255)
PRESS: Color = (33, 36, 42, 255)
ACCENT: Color = (245, 165, 36, 255)  # one accent: active and primary things
ACCENT_HOVER: Color = (255, 184, 72, 255)
ON_ACCENT: Color = (28, 22, 12, 255)  # text on the accent
WARN: Color = (240, 120, 100, 255)
CLEAR: Color = (0, 0, 0, 0)


@dataclass
class Rect:
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


def text_width(text: str, ui: float, size: float = FONT, bold: bool = False) -> float:
    # an estimate, good enough for layout and it needs no font loaded
    return len(text) * size * (0.78 if bold else 0.68) * ui


class Widget:
    interactive = False

    def __init__(self) -> None:
        self.rect = Rect()
        self.ui = 1.0
        self.batch: Any = None
        self.group: Any = None
        self.shapes: list[Any] = []
        self.hovered = False
        self.pressed = False

    def children(self) -> Sequence[Widget]:
        return ()

    def walk(self) -> Iterator[Widget]:
        yield self
        for child in self.children():
            yield from child.walk()

    def measure(self, ui: float) -> tuple[float, float]:
        """Preferred (width, height) in pixels."""
        return 0.0, ROW * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        self.rect, self.ui = Rect(x, y, w, h), ui
        self.refresh()

    def hit(self, x: float, y: float) -> Widget | None:
        """The deepest interactive widget under (x, y)."""
        if not self.rect.contains(x, y):
            return None
        for child in self.children():
            found = child.hit(x, y)
            if found is not None:
                return found
        return self if self.interactive else None

    def press(self, x: float, y: float) -> None: ...

    def drag(self, x: float, y: float) -> None: ...

    def set_state(self, hovered: bool | None = None, pressed: bool | None = None) -> None:
        """Hover and pressed look; the menu sets these from mouse events."""
        if hovered is not None:
            self.hovered = hovered
        if pressed is not None:
            self.pressed = pressed
        self.refresh()

    def face_color(self, base: Color = FACE) -> Color:
        if self.pressed:
            return PRESS
        return HOVER if self.hovered else base

    # --- drawing ---

    def build(self, batch: Any, group: Any) -> None:
        self.delete()
        self.batch, self.group = batch, group
        self.make()
        for child in self.children():
            child.build(batch, group)
        self.refresh()

    def make(self) -> None:
        """Create this widget's shapes (called by build)."""

    def refresh(self) -> None:
        """Move and restyle the shapes to match rect and state."""

    def delete(self) -> None:
        for shape in self.shapes:
            shape.delete()
        self.shapes = []
        for child in self.children():
            child.delete()

    @property
    def built(self) -> bool:
        return bool(self.shapes)

    def _group(self, order: int) -> Any:
        from pyglet import graphics

        return graphics.Group(order, self.group)

    def _rect(self, color: Color, order: int = 0, radius: float = 0.0) -> Any:
        from pyglet import shapes

        if radius > 0:
            shape: Any = shapes.RoundedRectangle(
                0, 0, 4 * radius, 4 * radius, radius, color=color, batch=self.batch,
                group=self._group(order),
            )  # fmt: skip
        else:
            shape = shapes.Rectangle(
                0, 0, 1, 1, color=color, batch=self.batch, group=self._group(order)
            )
        self.shapes.append(shape)
        return shape

    def _circle(self, color: Color, order: int = 0) -> Any:
        from pyglet import shapes

        shape = shapes.Circle(0, 0, 1, color=color, batch=self.batch, group=self._group(order))
        self.shapes.append(shape)
        return shape

    def _label(
        self,
        color: Color = TEXT,
        bold: bool = False,
        multiline: bool = False,
        size: float = FONT,
    ) -> Any:
        from pyglet import text

        label = text.Label(
            "",
            multiline=multiline,
            width=10_000 if multiline else None,
            font_size=size * self.ui,
            dpi=96,  # sizes are ours to scale, not the platform's
            weight="bold" if bold else "normal",
            color=color,
            anchor_y="center",
            batch=self.batch,
            group=self._group(3),
        )
        self.shapes.append(label)
        return label


def _fit(shape: Any, r: Rect, inset: float = 0.0) -> None:
    shape.x, shape.y = r.x + inset, r.y + inset
    shape.width, shape.height = max(r.w - 2 * inset, 0), max(r.h - 2 * inset, 0)


class Label(Widget):
    def __init__(self, text: str, color: Color = TEXT, bold: bool = False, size: float = FONT):
        super().__init__()
        self._text, self._color, self.bold, self.size = text, color, bold, size

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            self._text = value
            if self.built:
                self.shapes[0].text = value

    @property
    def color(self) -> Color:
        return self._color

    @color.setter
    def color(self, value: Color) -> None:
        self._color = value
        if self.built:
            self.shapes[0].color = value

    def measure(self, ui: float) -> tuple[float, float]:
        lines = self._text.split("\n")
        width = max(text_width(line, ui, self.size, self.bold) for line in lines)
        return width, ROW * ui * (0.8 * len(lines) + 0.2) * self.size / FONT

    def make(self) -> None:
        label = self._label(self._color, self.bold, "\n" in self._text, self.size)
        label.text = self._text

    def refresh(self) -> None:
        if self.built:
            label, r = self.shapes[0], self.rect
            label.font_size = self.size * self.ui
            if label.multiline:
                label.anchor_y, label.y = "top", r.y + r.h - 0.1 * ROW * self.ui
            else:
                label.y = r.y + r.h / 2
            label.x = r.x


class Heading(Widget):
    """A small section title with a rule running to the right edge."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text.upper()

    def measure(self, ui: float) -> tuple[float, float]:
        return text_width(self.text, ui, FONT * 0.8, bold=True) + 4 * PAD * ui, ROW * ui * 0.9

    def make(self) -> None:
        self._label(DIM, bold=True, size=FONT * 0.8)
        self._rect(EDGE)

    def refresh(self) -> None:
        if self.built:
            label, rule = self.shapes
            r, ui = self.rect, self.ui
            label.text, label.font_size = self.text, FONT * 0.8 * ui
            mid = r.y + r.h * 0.4  # a little low: headings belong to what follows
            label.position = (r.x, mid, 0)
            start = r.x + text_width(self.text, ui, FONT * 0.8, bold=True) + PAD * ui
            _fit(rule, Rect(start, mid, max(r.x + r.w - start, 0), max(ui, 1)))


class Spacer(Widget):
    def __init__(self, height: float = GAP) -> None:
        super().__init__()
        self.height = height

    def measure(self, ui: float) -> tuple[float, float]:
        return 0.0, self.height * ui


class Button(Widget):
    """A rounded button. `key` is its keyboard shortcut, shown faintly after the text."""

    interactive = True

    def __init__(
        self,
        text: str,
        on_click: Callable[[], None] | None = None,
        key: str = "",
        icon: str = "",
    ) -> None:
        super().__init__()
        self.text, self.on_click, self.key = text, on_click, key
        self.active = False  # drawn in the accent colour: the primary action, or chosen
        self.icon = icon  # drawn before the text (icons.py), or alone when there's no text
        self.icon_shapes: list[Any] = []

    def measure(self, ui: float) -> tuple[float, float]:
        if self.icon and not self.caption():
            return ROW * ui, ROW * ui
        return self._content_width(ui) + 3 * PAD * ui, ROW * ui

    def _icon_size(self, ui: float) -> float:
        return 0.55 * ROW * ui if self.icon else 0.0

    def _content_width(self, ui: float) -> float:
        width = text_width(self.caption(), ui)
        if self.icon:
            width += self._icon_size(ui) + (PAD * ui * 0.6 if self.caption() else 0)
        if self.key:
            width += PAD * ui + text_width(self.key, ui, SMALL)
        return width

    def press(self, x: float, y: float) -> None:
        if self.on_click is not None:
            self.on_click()
        self.refresh()

    def caption(self) -> str:
        return self.text

    def base_color(self) -> Color:
        if self.active:
            return ACCENT_HOVER if self.hovered and not self.pressed else ACCENT
        return self.face_color()

    def text_color(self) -> Color:
        return ON_ACCENT if self.active else TEXT

    def key_color(self) -> Color:
        return (*ON_ACCENT[:3], 150) if self.active else FAINT

    def make(self) -> None:
        self._rect(self.base_color(), radius=RADIUS * self.ui)
        self._label()
        self._label(FAINT, size=SMALL)

    def delete(self) -> None:
        for shape in self.icon_shapes:
            shape.delete()
        self.icon_shapes = []
        super().delete()

    def _draw_icon(self, x: float, cy: float) -> float:
        """Draw the icon with its left edge at x; returns where the text can start."""
        for shape in self.icon_shapes:
            shape.delete()
        self.icon_shapes = []
        if not self.icon:
            return x
        from sdc.app import icons

        size = self._icon_size(self.ui)
        color = self.key_color() if isinstance(self, FoldButton) else self.text_color()
        self.icon_shapes = icons.draw(
            self.icon, x + size / 2, cy, size, color, self.batch, self._group(3)
        )
        return x + size + (PAD * self.ui * 0.6 if self.caption() else 0)

    def refresh(self) -> None:
        if self.built:
            face, label, key = self.shapes[:3]
            r, ui = self.rect, self.ui
            _fit(face, r)
            face.color = self.base_color()
            label.text, label.font_size, label.color = self.caption(), FONT * ui, self.text_color()
            key.text, key.font_size, key.color = self.key, SMALL * ui, self.key_color()
            # icon, text and key centred together, measured now the font has them
            width = label.content_width + (PAD * ui + key.content_width if self.key else 0)
            if self.icon:
                width += self._icon_size(ui) + (PAD * ui * 0.6 if self.caption() else 0)
            x = r.x + max((r.w - width) / 2, PAD * ui if self.caption() else 0)
            x = self._draw_icon(x, r.y + r.h / 2)
            label.position = (x, r.y + r.h / 2, 0)
            key.position = (x + label.content_width + PAD * ui, r.y + r.h / 2, 0)


class BigButton(Button):
    """The panel's main action: taller, larger text, in the accent colour."""

    def __init__(self, text: str, on_click: Callable[[], None] | None = None) -> None:
        super().__init__(text, on_click)
        self.active = True

    def _content_width(self, ui: float) -> float:
        return text_width(self.caption(), ui, FONT * 1.15, bold=True)

    def measure(self, ui: float) -> tuple[float, float]:
        return self._content_width(ui) + 4 * PAD * ui, 1.6 * ROW * ui

    def refresh(self) -> None:
        super().refresh()
        if self.built:
            label = self.shapes[1]
            label.font_size, label.weight = FONT * 1.15 * self.ui, "bold"
            label.anchor_x = "center"
            label.position = (self.rect.x + self.rect.w / 2, self.rect.y + self.rect.h / 2, 0)

    def set_text(self, text: str) -> None:
        if text != self.text:
            self.text = text
            self.refresh()


class Switch(Widget):
    """Shows one of its children at a time, e.g. a panel's normal and drawing tools."""

    def __init__(self, *options: Widget) -> None:
        super().__init__()
        self.options, self.which = list(options), 0

    def show(self, index: int) -> bool:
        """Switch to `index`; True if that changed what's shown (lay the panel out again)."""
        if index == self.which:
            return False
        self.options[self.which].delete()
        self.which = index
        return True

    def children(self) -> Sequence[Widget]:
        return (self.options[self.which],)

    def measure(self, ui: float) -> tuple[float, float]:
        return self.options[self.which].measure(ui)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        self.options[self.which].place(x, y, w, h, ui)


class FlatButton(Button):
    """A button with no face until the mouse is over it, e.g. a panel's close button."""

    def base_color(self) -> Color:
        return self.face_color(CLEAR)


class FoldButton(FlatButton):
    """A section's header that folds it: dim text, left aligned, "show" or "hide" after it."""

    def base_color(self) -> Color:
        return CLEAR

    def text_color(self) -> Color:
        return TEXT if self.hovered else DIM

    def key_color(self) -> Color:
        return ACCENT if self.hovered else FAINT

    def measure(self, ui: float) -> tuple[float, float]:
        return self._content_width(ui), ROW * ui

    def refresh(self) -> None:
        super().refresh()
        if self.built:
            label, key = self.shapes[1:3]
            label.x = self.rect.x
            key.x = self.rect.x + label.content_width + PAD * self.ui
            # the chevron goes after the text
            cy = self.rect.y + self.rect.h / 2
            self._draw_icon(label.x + label.content_width + PAD * self.ui * 0.6, cy)


class TabButton(FlatButton):
    """A big button in the bottom bar: an icon and a word, with an accent bar over the open one.
    Without text it's just the icon (settings, help)."""

    ICON = 20  # points

    def __init__(
        self, text: str, on_click: Callable[[], None] | None = None, icon: str = ""
    ) -> None:
        super().__init__(text, on_click, icon=icon)

    def _content_width(self, ui: float) -> float:
        width = self.ICON * ui if self.icon else 0.0
        if self.text:
            width += (PAD * ui if self.icon else 0) + text_width(self.text, ui, FONT * 1.15, True)
        return width

    def measure(self, ui: float) -> tuple[float, float]:
        side = 3 if self.text else 2.2
        return self._content_width(ui) + side * PAD * ui, ROW * ui * 1.9

    def make(self) -> None:
        super().make()
        self._rect(ACCENT, order=1, radius=0)

    def text_color(self) -> Color:
        return TEXT if self.active or self.hovered else DIM

    def refresh(self) -> None:
        if not self.built:
            return
        face, label, key, bar = self.shapes
        r, ui = self.rect, self.ui
        thick = 3 * ui
        _fit(face, Rect(r.x + 2 * ui, r.y + PAD * ui * 0.6, r.w - 4 * ui, r.h - 1.2 * PAD * ui))
        face.color = self.base_color()
        _fit(bar, Rect(r.x + PAD * ui, r.y + r.h - thick, r.w - 2 * PAD * ui, thick))
        bar.visible = self.active
        key.text = ""
        label.text, label.font_size, label.color = self.text, FONT * 1.15 * ui, self.text_color()
        label.weight = "bold"
        x = r.x + (r.w - self._content_width(ui)) / 2
        cy = r.y + r.h / 2
        for shape in self.icon_shapes:
            shape.delete()
        self.icon_shapes = []
        if self.icon:
            from sdc.app import icons

            size = self.ICON * ui
            color = ACCENT if self.active else self.text_color()
            self.icon_shapes = icons.draw(
                self.icon, x + size / 2, cy, size, color, self.batch, self._group(3)
            )
            x += size + PAD * ui
        label.position = (x, cy, 0)


class Cycle(Button):
    """A button that steps through a list of choices: "Speed: 4x"."""

    def __init__(
        self,
        text: str,
        options: Sequence[str],
        index: int = 0,
        on_change: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(text)
        self.options, self.index, self.on_change = list(options), index, on_change

    def measure(self, ui: float) -> tuple[float, float]:
        longest = max(self.options, key=len)
        return text_width(f"{self.text}: {longest}  >", ui) + 3 * PAD * ui, ROW * ui

    def caption(self) -> str:
        return f"{self.text}: {self.options[self.index]}  >"

    def press(self, x: float, y: float) -> None:
        self.index = (self.index + 1) % len(self.options)
        if self.on_change is not None:
            self.on_change(self.index)
        self.refresh()


class Choice(Widget):
    """Pick one of a few options, all in view: a segmented control."""

    def __init__(
        self,
        options: Sequence[str],
        index: int = 0,
        on_change: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__()
        self.on_change = on_change
        self.buttons = [Button(text, self._chooser(i)) for i, text in enumerate(options)]
        self.index = -1
        self.set(index)

    def _chooser(self, i: int) -> Callable[[], None]:
        def choose() -> None:
            self.set(i)
            if self.on_change is not None:
                self.on_change(i)

        return choose

    def set(self, index: int) -> None:
        """Show `index` as chosen, without reporting it (it may have changed elsewhere)."""
        if index == self.index:
            return
        self.index = index
        for i, button in enumerate(self.buttons):
            button.active = i == index
            button.refresh()

    def children(self) -> Sequence[Widget]:
        return self.buttons

    def measure(self, ui: float) -> tuple[float, float]:
        widest = max(b.measure(ui)[0] for b in self.buttons)
        return widest * len(self.buttons) + 2 * ui * (len(self.buttons) - 1), ROW * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        gap = 2 * ui
        each = (w - gap * (len(self.buttons) - 1)) / len(self.buttons)
        for i, button in enumerate(self.buttons):
            button.place(x + i * (each + gap), y, each, h, ui)


class Toggle(Widget):
    """An on/off switch with its label to the right."""

    interactive = True

    def __init__(
        self, text: str, value: bool = False, on_change: Callable[[bool], None] | None = None
    ) -> None:
        super().__init__()
        self.text, self.value, self.on_change = text, value, on_change

    def measure(self, ui: float) -> tuple[float, float]:
        return 1.2 * ROW * ui + PAD * ui + text_width(self.text, ui), ROW * ui

    def press(self, x: float, y: float) -> None:
        self.value = not self.value
        if self.on_change is not None:
            self.on_change(self.value)
        self.refresh()

    def make(self) -> None:
        h = 0.62 * ROW * self.ui
        self._rect(FACE, radius=h / 2)
        self._circle(TEXT, order=1)
        self._label()

    def refresh(self) -> None:
        if self.built:
            track, knob, label = self.shapes
            r, ui = self.rect, self.ui
            h, w = 0.62 * ROW * ui, 1.2 * ROW * ui
            pill = Rect(r.x, r.y + (r.h - h) / 2, w, h)
            _fit(track, pill)
            if self.value:
                track.color = ACCENT_HOVER if self.hovered else ACCENT
            else:
                track.color = HOVER if self.hovered else FACE
            knob.radius = h / 2 - 2.5 * ui
            cx = pill.x + (w - h / 2 if self.value else h / 2)
            knob.position = (cx, pill.y + h / 2)
            knob.color = TEXT if self.value else DIM
            label.text, label.font_size = self.text, FONT * ui
            label.color = TEXT if self.value or self.hovered else DIM
            label.position = (r.x + w + PAD * ui, r.y + r.h / 2, 0)


class Slider(Widget):
    """Name and value on the left, the bar on the right. Click or drag anywhere on the bar."""

    interactive = True

    def __init__(
        self,
        text: str,
        lo: float,
        hi: float,
        value: float,
        on_change: Callable[[float], None] | None = None,
        fmt: str = "{:.2f}",
        step: float = 0.0,
    ) -> None:
        super().__init__()
        self.text, self.lo, self.hi, self.fmt, self.step = text, lo, hi, fmt, step
        self.value, self.on_change = value, on_change

    def measure(self, ui: float) -> tuple[float, float]:
        return 2 * text_width(f"{self.text}  {self.fmt.format(self.hi)}", ui), ROW * ui

    def bar(self) -> Rect:
        r, knob = self.rect, 0.3 * ROW * self.ui
        # the knob's centre can reach both ends without poking out of the widget
        return Rect(r.x + r.w * 0.5 + knob, r.y, r.w * 0.5 - 2 * knob, r.h)

    def press(self, x: float, y: float) -> None:
        self.drag(x, y)

    def drag(self, x: float, y: float) -> None:
        bar = self.bar()
        t = min(max((x - bar.x) / max(bar.w, 1e-9), 0.0), 1.0)
        value = self.lo + t * (self.hi - self.lo)
        if self.step:
            value = self.lo + round((value - self.lo) / self.step) * self.step
        if value != self.value:
            self.value = value
            if self.on_change is not None:
                self.on_change(value)
        self.refresh()

    def make(self) -> None:
        self._rect(FACE, radius=0.09 * ROW * self.ui)
        self._rect(ACCENT, order=1, radius=0.09 * ROW * self.ui)
        self._circle(TEXT, order=2)
        self._label()
        self._label(DIM)

    def refresh(self) -> None:
        if self.built:
            track, fill, knob, label, value = self.shapes
            r, ui = self.rect, self.ui
            bar, thick = self.bar(), 0.18 * ROW * ui
            line = Rect(bar.x, bar.y + (bar.h - thick) / 2, bar.w, thick)
            _fit(track, line)
            t = (self.value - self.lo) / ((self.hi - self.lo) or 1)
            _fit(fill, Rect(line.x, line.y, max(line.w * t, thick), line.h))
            fill.visible = t > 0
            grow = 1.2 if self.hovered or self.pressed else 1.0
            knob.radius = 0.28 * ROW * ui * grow
            knob.position = (line.x + line.w * t, line.y + line.h / 2)
            knob.color = TEXT if self.hovered or self.pressed else (210, 212, 218, 255)
            label.text, label.font_size = self.text, FONT * ui
            label.position = (r.x, r.y + r.h / 2, 0)
            value.text, value.font_size = self.fmt.format(self.value), FONT * ui
            value.anchor_x = "right"
            value.position = (r.x + r.w * 0.5 - PAD * ui, r.y + r.h / 2, 0)


class Column(Widget):
    """Children stacked top to bottom, each as wide as the column."""

    def __init__(self, *children: Widget, gap: float = GAP) -> None:
        super().__init__()
        self.items, self.gap = list(children), gap

    def children(self) -> Sequence[Widget]:
        return self.items

    def measure(self, ui: float) -> tuple[float, float]:
        sizes = [c.measure(ui) for c in self.items]
        gaps = self.gap * ui * max(len(sizes) - 1, 0)
        return max((w for w, _ in sizes), default=0), sum(h for _, h in sizes) + gaps

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        top = y + h
        for child in self.items:
            ch = child.measure(ui)[1]
            top -= ch
            child.place(x, top, w, ch, ui)
            top -= self.gap * ui


class Row(Widget):
    """Children side by side. With `stretch`, they share the width in proportion to their
    preferred widths; without, each keeps its preferred width, packed from the left."""

    def __init__(self, *children: Widget, gap: float = GAP, stretch: bool = True) -> None:
        super().__init__()
        self.items, self.gap, self.stretch = list(children), gap, stretch

    def children(self) -> Sequence[Widget]:
        return self.items

    def measure(self, ui: float) -> tuple[float, float]:
        sizes = [c.measure(ui) for c in self.items]
        gaps = self.gap * ui * max(len(sizes) - 1, 0)
        return sum(w for w, _ in sizes) + gaps, max((h for _, h in sizes), default=0)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        widths = [c.measure(ui)[0] for c in self.items]
        free = w - self.gap * ui * max(len(widths) - 1, 0)
        total = sum(widths) or 1
        scale = free / total if self.stretch else 1.0
        for child, cw in zip(self.items, widths, strict=True):
            child.place(x, y, cw * scale, h, ui)
            x += cw * scale + self.gap * ui


class Collapsible(Widget):
    """A section that starts folded: a header line that shows or hides `body`.

    The space it takes changes, so `on_toggle` must lay the panel out again."""

    def __init__(
        self, text: str, body: Widget, on_toggle: Callable[[], None] | None = None
    ) -> None:
        super().__init__()
        self.text, self.body, self.on_toggle = text, body, on_toggle
        self.open = False
        self.header = FoldButton(text, self.toggle, icon="down")

    def toggle(self) -> None:
        if self.open:
            self.body.delete()  # it leaves the tree, so nothing else would delete it
        self.open = not self.open
        self.header.icon = "up" if self.open else "down"
        if self.on_toggle is not None:
            self.on_toggle()

    def children(self) -> Sequence[Widget]:
        return (self.header, self.body) if self.open else (self.header,)

    def measure(self, ui: float) -> tuple[float, float]:
        hw, hh = self.header.measure(ui)
        if not self.open:
            return hw, hh
        bw, bh = self.body.measure(ui)
        return max(hw, bw), hh + GAP * ui + bh

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        hw, hh = self.header.measure(ui)
        self.header.place(x, y + h - hh, hw, hh, ui)
        if self.open:
            self.body.place(x, y, w, h - hh - GAP * ui, ui)


def _clip_group(view: Rect, ratio: Callable[[], float], parent: Any) -> Any:
    """A group that draws only inside `view` (window pixels; `ratio` gives framebuffer pixels
    per window pixel)."""
    from pyglet import gl, graphics

    class Clip(graphics.Group):
        def set_state(self) -> None:
            r = ratio()
            gl.glEnable(gl.GL_SCISSOR_TEST)
            gl.glScissor(
                int(view.x * r), int(view.y * r), int(max(view.w, 0) * r), int(max(view.h, 0) * r)
            )

        def unset_state(self) -> None:
            gl.glDisable(gl.GL_SCISSOR_TEST)

    return Clip(0, parent)


class Panel(Widget):
    """A titled, rounded box around one child, with a close button when given `on_close`.

    A body taller than the panel scrolls (`scroll_by`), clipped to the panel."""

    def __init__(
        self,
        title: str,
        body: Widget,
        on_close: Callable[[], None] | None = None,
        subtitle: str = "",
    ) -> None:
        super().__init__()
        self.title = Label(title, TEXT, bold=True, size=TITLE)
        self.subtitle = Label(subtitle, DIM) if subtitle else None
        self.body = body
        self.close = FlatButton("", on_close, icon="close") if on_close is not None else None
        self.view = Rect()  # where the body shows
        self.scroll = 0.0  # pixels the body is moved up by
        self.overflow = 0.0  # how far it can be
        self.pixel_ratio = 1.0

    def _heads(self) -> tuple[Label, ...]:
        return (self.title,) + ((self.subtitle,) if self.subtitle is not None else ())

    def children(self) -> Sequence[Widget]:
        heads: tuple[Widget, ...] = self._heads()
        return heads + (self.body,) + ((self.close,) if self.close is not None else ())

    def _head_height(self, ui: float) -> float:
        return sum(h.measure(ui)[1] for h in self._heads())

    def measure(self, ui: float) -> tuple[float, float]:
        tw = max(h.measure(ui)[0] for h in self._heads())
        bw, bh = self.body.measure(ui)
        pad = 1.6 * PAD * ui
        return max(tw + ROW * ui, bw) + 2 * pad, self._head_height(ui) + bh + 2 * pad + 2 * GAP * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        pad = 1.6 * PAD * ui
        top = y + h - pad
        for head in self._heads():
            hh = head.measure(ui)[1]
            top -= hh
            head.place(x + pad, top, w - 2 * pad - ROW * ui, hh, ui)
        if self.close is not None:
            size, th = ROW * ui, self.title.measure(ui)[1]
            ty = y + h - pad - th
            self.close.place(
                x + w - pad - size + PAD * ui / 2, ty + (th - size) / 2, size, size, ui
            )
        view = Rect(x + pad, y + pad, w - 2 * pad, top - 2 * GAP * ui - (y + pad))
        self.view.x, self.view.y, self.view.w, self.view.h = view.x, view.y, view.w, view.h
        need = max(self.body.measure(ui)[1], view.h)
        self.overflow = need - view.h
        self.scroll = min(max(self.scroll, 0.0), self.overflow)
        self.body.place(view.x, view.y + view.h - need + self.scroll, view.w, need, ui)
        self.refresh()

    def scroll_by(self, pixels: float) -> None:
        self.scroll += pixels
        r = self.rect
        self.place(r.x, r.y, r.w, r.h, self.ui)

    def hit(self, x: float, y: float) -> Widget | None:
        if self.body.rect.contains(x, y) and not self.view.contains(x, y):
            return self  # scrolled out of sight: only the panel is there
        # the panel swallows clicks on its background, so they don't reach the world behind
        found = super().hit(x, y)
        return found if found is not None else (self if self.rect.contains(x, y) else None)

    def build(self, batch: Any, group: Any) -> None:
        self.delete()
        self.batch, self.group = batch, group
        self.make()
        clip = _clip_group(self.view, lambda: self.pixel_ratio, group)
        for child in self.children():
            child.build(batch, clip if child is self.body else group)
        self.refresh()

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        # backgrounds go below every widget (orders are shared across the whole UI batch)
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)
        self._rect(FACE, order=1, radius=1.5 * self.ui)  # scroll thumb

    def refresh(self) -> None:
        if self.built:
            edge, face, thumb = self.shapes
            _fit(edge, self.rect)
            _fit(face, self.rect, inset=max(self.ui, 1))
            v, need = self.view, self.view.h + self.overflow
            thumb.visible = self.overflow > 0.5  # not for rounding errors
            if need > 0:
                h = v.h * v.h / need
                y = v.y + (v.h - h) * (1 - self.scroll / max(self.overflow, 1e-9))
                _fit(thumb, Rect(v.x + v.w + 0.6 * PAD * self.ui, y, 3 * self.ui, h))


class Box(Widget):
    """A plain background behind one child, with padding."""

    def __init__(self, body: Widget, color: Color = PANEL, radius: float = 0.0) -> None:
        super().__init__()
        self.body, self.color, self.radius = body, color, radius

    def children(self) -> Sequence[Widget]:
        return (self.body,)

    def measure(self, ui: float) -> tuple[float, float]:
        w, h = self.body.measure(ui)
        return w + 2 * PAD * ui, h + 2 * PAD * ui

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        pad = PAD * ui
        self.body.place(x + pad, y + pad, w - 2 * pad, h - 2 * pad, ui)

    def hit(self, x: float, y: float) -> Widget | None:
        found = super().hit(x, y)
        return found if found is not None else (self if self.rect.contains(x, y) else None)

    def make(self) -> None:
        self._rect(self.color, order=-1, radius=self.radius * self.ui)

    def refresh(self) -> None:
        if self.built:
            _fit(self.shapes[0], self.rect)


class Card(Button):
    """A big choice: a title, a line or two about it, and its key in the corner."""

    def __init__(
        self, title: str, about: str, on_click: Callable[[], None] | None = None, key: str = ""
    ) -> None:
        super().__init__(title, on_click, key)
        self.about = about

    def measure(self, ui: float) -> tuple[float, float]:
        lines = self.about.split("\n")
        width = max(
            text_width(self.text, ui, TITLE, bold=True), *(text_width(s, ui) for s in lines)
        )
        return max(width + 4 * PAD * ui, 260 * ui), 3.2 * ROW * ui + 0.8 * ROW * ui * len(lines)

    def make(self) -> None:
        radius = RADIUS * 1.4 * self.ui
        self._rect(EDGE, radius=radius)
        self._rect(FACE, order=1, radius=radius)
        self._label(bold=True, size=TITLE)
        self._label(DIM, multiline=True)
        self._label(FAINT, size=SMALL)
        self._rect(ACCENT, order=2, radius=1.5 * self.ui)

    def refresh(self) -> None:
        if self.built:
            edge, face, title, about, key, mark = self.shapes
            r, ui, pad = self.rect, self.ui, 2 * PAD * self.ui
            lit = self.hovered or self.active
            _fit(edge, r)
            edge.color = ACCENT if lit else EDGE
            _fit(face, r, inset=max(1.5 * ui, 1))
            face.color = PRESS if self.pressed else (HOVER if lit else FACE)
            _fit(mark, Rect(r.x + pad, r.y + r.h - pad - 3 * ui, 3 * ROW * ui * 0.5, 3 * ui))
            title.text, title.font_size = self.text, TITLE * ui
            if title.content_width > r.w - 2 * pad:  # the estimate was short: never overflow
                title.font_size = TITLE * ui * (r.w - 2 * pad) / title.content_width
            title.position = (r.x + pad, r.y + r.h - pad - 0.9 * ROW * ui, 0)
            about.text, about.font_size = self.about, FONT * ui
            about.anchor_y = "top"
            about.position = (r.x + pad, r.y + r.h - pad - 1.6 * ROW * ui, 0)
            key.text, key.font_size = f"press {self.key}" if self.key else "", SMALL * ui
            key.anchor_x = "right"
            key.position = (r.x + r.w - pad, r.y + pad * 0.9, 0)
