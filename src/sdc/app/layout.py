"""Widgets that hold other widgets: columns, rows, folding parts and the panel around them."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from sdc.app.scrolling import LANE, ScrollBox
from sdc.app.widgets import (
    DIM,
    EDGE,
    GAP,
    PAD,
    PANEL,
    RADIUS,
    ROW,
    TEXT,
    TITLE,
    Color,
    FlatButton,
    FoldButton,
    Label,
    Widget,
    _fit,
)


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


class Shown(Widget):
    """Something that is only there while it's of use, like the sliders of a custom goal."""

    def __init__(self, body: Widget, on: bool, on_change: Callable[[], None]) -> None:
        super().__init__()
        self.body, self.on, self.on_change = body, on, on_change

    def show(self, on: bool) -> None:
        if on == self.on:
            return
        if self.on:
            self.body.delete()  # it leaves the tree, so nothing else would delete it
        self.on = on
        self.on_change()  # the panel has to be laid out again

    def children(self) -> Sequence[Widget]:
        return (self.body,) if self.on else ()

    def measure(self, ui: float) -> tuple[float, float]:
        return self.body.measure(ui) if self.on else (0.0, 0.0)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        if self.on:
            self.body.place(x, y, w, h, ui)


class Panel(Widget):
    """A titled, rounded box around one child, with a close button when given `on_close`.

    A body taller than the panel scrolls."""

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
        self.box = ScrollBox(body)
        self.pixel_ratio = 1.0
        for part in self.walk():
            if isinstance(part, ScrollBox):
                part.ratio = lambda: self.pixel_ratio

    def _heads(self) -> tuple[Label, ...]:
        return (self.title,) + ((self.subtitle,) if self.subtitle is not None else ())

    def children(self) -> Sequence[Widget]:
        heads: tuple[Widget, ...] = self._heads()
        return heads + (self.box,) + ((self.close,) if self.close is not None else ())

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
        # the scroll bar goes in the padding
        height = top - 2 * GAP * ui - (y + pad)
        self.box.place(x + pad, y + pad, w - 2 * pad + LANE * ui, height, ui)
        self.refresh()

    def hit(self, x: float, y: float) -> Widget | None:
        # the panel swallows clicks on its background, so they don't reach the world behind
        found = super().hit(x, y)
        return found if found is not None else (self if self.rect.contains(x, y) else None)

    def scroll_at(self, x: float, y: float, pixels: float) -> None:
        """Scroll what is under the mouse, or what's around it once that is at its end."""
        boxes = [w for w in self.walk() if isinstance(w, ScrollBox) and w.rect.contains(x, y)]
        for box in reversed(boxes or [self.box]):
            if box.glide_by(pixels):
                return

    def glide(self, dt: float) -> bool:
        boxes = [w for w in self.walk() if isinstance(w, ScrollBox)]
        return any([box.glide(dt) for box in boxes])

    def make(self) -> None:
        radius = RADIUS * 1.6 * self.ui
        # backgrounds go below every widget (orders are shared across the whole UI batch)
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)

    def refresh(self) -> None:
        if self.built:
            edge, face = self.shapes
            _fit(edge, self.rect)
            _fit(face, self.rect, inset=max(self.ui, 1))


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
