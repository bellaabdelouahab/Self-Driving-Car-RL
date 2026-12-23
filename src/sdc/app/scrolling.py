"""A part of a panel that scrolls: with the wheel, or by its bar."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from sdc.app.widgets import ACCENT, DIM, FACE, Rect, Widget, _fit

LANE = 14  # points at the right for the bar
BAR = 6
GLIDE = 18.0  # how fast it glides, per second
SHORTEST = 28  # points; a smaller handle is hard to grab


def clip_group(view: Rect, ratio: Callable[[], float], parent: Any) -> Any:
    """A group that draws only inside `view` (window pixels; `ratio` gives framebuffer pixels
    per window pixel), and inside the clip around it if there is one."""
    from pyglet import gl, graphics

    outer = parent
    while outer is not None and not hasattr(outer, "area"):
        outer = outer.parent

    # a class of its own each time: pyglet takes two groups of one class for the same group
    class Clip(graphics.Group):
        def area(self) -> tuple[float, float, float, float]:
            """Left, bottom, right and top of what shows."""
            left, bottom, right, top = view.x, view.y, view.x + view.w, view.y + view.h
            if outer is not None:
                a = outer.area()
                left, bottom = max(left, a[0]), max(bottom, a[1])
                right, top = min(right, a[2]), min(top, a[3])
            return left, bottom, max(right, left), max(top, bottom)

        def set_state(self) -> None:
            left, bottom, right, top = (int(v * ratio()) for v in self.area())
            gl.glEnable(gl.GL_SCISSOR_TEST)
            gl.glScissor(left, bottom, right - left, top - bottom)

        def unset_state(self) -> None:
            if outer is not None:
                outer.set_state()
            else:
                gl.glDisable(gl.GL_SCISSOR_TEST)

    return Clip(0, parent)


class ScrollBox(Widget):
    """Shows `body` through a window at most `tall` points high (no limit: as high as it's given).

    A `tall` that cuts a row in half shows there is more below."""

    interactive = True

    def __init__(self, body: Widget, tall: float | None = None) -> None:
        super().__init__()
        self.body, self.tall = body, tall
        self.view = Rect()
        self.scroll = 0.0  # pixels the body is moved up by
        self.overflow = 0.0  # how far it can be
        self.goal: float | None = None  # where it is gliding to
        self.grabbed = 0.0  # where on the handle the mouse holds it
        self.ratio: Callable[[], float] = lambda: 1.0

    def children(self) -> Sequence[Widget]:
        return (self.body,)

    def measure(self, ui: float) -> tuple[float, float]:
        w, h = self.body.measure(ui)
        return w + LANE * ui, h if self.tall is None else min(h, self.tall * ui)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        width = w - LANE * ui
        self.view.x, self.view.y, self.view.w, self.view.h = x, y, width, h
        need = max(self.body.measure(ui)[1], h)
        self.overflow = need - h
        self.scroll = min(max(self.scroll, 0.0), self.overflow)
        self.body.place(x, y + h - need + self.scroll, width, need, ui)
        super().place(x, y, w, h, ui)

    def scroll_to(self, where: float) -> None:
        self.goal, self.scroll = None, where
        r = self.rect
        self.place(r.x, r.y, r.w, r.h, self.ui)

    def glide_by(self, pixels: float) -> bool:
        """Set off that way. False at its end: whatever is around it can scroll instead."""
        now = self.scroll if self.goal is None else self.goal
        goal = min(max(now + pixels, 0.0), self.overflow)
        if abs(goal - now) < 0.5:
            return False
        self.goal = goal
        return True

    def glide(self, dt: float) -> bool:
        """A bit further on the way, called every frame. True if it moved."""
        if self.goal is None:
            return False
        goal, left = self.goal, self.goal - self.scroll
        if abs(left) < 0.5:
            self.scroll_to(goal)
        else:
            self.scroll_to(self.scroll + left * (1 - math.exp(-GLIDE * dt)))
            self.goal = goal
        return True

    def reveal(self, child: Widget) -> None:
        """Scroll just far enough to show all of `child`."""
        c, v = child.rect, self.view
        above, below = c.y + c.h - (v.y + v.h), v.y - c.y
        if above > 0:
            self.scroll_to(self.scroll - above)
        elif below > 0:
            self.scroll_to(self.scroll + below)

    # --- the bar ---

    def handle(self) -> Rect:
        r, ui = self.rect, self.ui
        h = max(r.h * r.h / max(r.h + self.overflow, 1e-9), min(SHORTEST * ui, r.h))
        y = r.y + (r.h - h) * (1 - self.scroll / max(self.overflow, 1e-9))
        return Rect(r.x + r.w - BAR * ui, y, BAR * ui, h)

    def hit(self, x: float, y: float) -> Widget | None:
        if not self.rect.contains(x, y):
            return None
        if x > self.view.x + self.view.w:
            return self if self.overflow > 0.5 else None
        return self.body.hit(x, y)

    def press(self, x: float, y: float) -> None:
        handle = self.handle()
        on_it = handle.y <= y <= handle.y + handle.h
        self.grabbed = y - handle.y if on_it else handle.h / 2  # beside it: jump there
        self.drag(x, y)

    def drag(self, x: float, y: float) -> None:
        r, h = self.rect, self.handle().h
        free = r.h - h
        if free > 0:
            share = 1 - (y - self.grabbed - r.y) / free
            self.scroll_to(share * self.overflow)

    # --- drawing ---

    def build(self, batch: Any, group: Any) -> None:
        self.delete()
        self.batch, self.group = batch, group
        self.make()
        self.body.build(batch, clip_group(self.view, self.ratio, group))
        self.refresh()

    def make(self) -> None:
        self._rect(FACE, radius=BAR / 2 * self.ui)
        self._rect(DIM, order=1, radius=BAR / 2 * self.ui)

    def refresh(self) -> None:
        if self.built:
            lane, handle = self.shapes
            lane.visible = handle.visible = self.overflow > 0.5  # not for rounding errors
            where = self.handle()
            _fit(lane, Rect(where.x, self.rect.y, where.w, self.rect.h))
            _fit(handle, where)
            handle.color = ACCENT if self.hovered or self.pressed else DIM
