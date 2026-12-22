"""Widgets that hold other widgets: columns, rows, folding parts and the panel around them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from sdc.app.widgets import (
    DIM,
    EDGE,
    FACE,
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
    Rect,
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
