"""The track drawing tool: an input layer plus its preview, on top of editor.Stroke.

Hold the left button and draw; the right button still pans. Shift+wheel sets the width of
what comes next, Ctrl+Z / Ctrl+Y undo and redo, L closes the loop from wherever the end is,
Enter finishes, Esc gives up. Coming back to the start closes the loop too, and going back
over the road just drawn erases it. Near the window edge the view follows the pen.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np
import pyglet
from pyglet import shapes

from sdc.app.ribbon import Ribbon
from sdc.app.track_drawing import WIDTH_RANGE, Curve, Stroke
from sdc.simulator import geometry as geo

if TYPE_CHECKING:
    from sdc.app.window import Window

LINE_PX = 2.0
EDGE_PX = 40  # pen this close to the window edge pans the view
EDGE_SPEED = 8  # pixels of pan per mouse move there
OK = (120, 220, 140, 255)
BAD = (240, 80, 70, 255)
CENTRE = (120, 170, 255, 160)
WALL = (230, 230, 230, 255)
ASPHALT = (84, 86, 90, 255)
ROAD, PAINT, PEN = (pyglet.graphics.Group(order=k) for k in range(3))  # bottom to top


class DrawTool:
    def __init__(self, window: Window) -> None:
        self.window = window
        self.stroke: Stroke | None = None
        self.pen = False
        self.mouse = np.zeros(2)  # world
        self.batch = pyglet.graphics.Batch()
        self.track_shapes: list[shapes.ShapeBase] = []
        self.pen_shapes: list[shapes.ShapeBase] = []
        self.drawn: tuple[object, ...] = ()
        self.width = 2.0  # remembered between strokes

    @property
    def active(self) -> bool:
        return self.stroke is not None

    def start(self, stroke: Stroke | None = None) -> None:
        self.stroke = stroke or Stroke(width=self.width)
        self.drawn = ()

    def stop(self) -> None:
        self.stroke, self.pen, self.drawn = None, False, ()
        for shape in (*self.track_shapes, *self.pen_shapes):
            shape.delete()
        self.track_shapes, self.pen_shapes = [], []

    def set_width(self, width: float) -> None:
        self.width = float(np.clip(width, *WIDTH_RANGE))
        if self.stroke is not None:
            self.stroke.set_width(self.width)

    def status(self) -> str:
        s = self.stroke
        if s is None:
            return ""
        if s.closed:
            return "closed loop  -  Enter to save, Ctrl+Z to reopen"
        if s.close_error:
            return s.close_error
        if s.cursor is not None:
            kinds = sorted({p.kind for p in s.problems})
            why = "bend too tight" if kinds == ["knot"] else "too close to the track"
            return f"{why}: go back to erase"
        if s.near_start(*self.mouse):
            return "let go to close the loop"
        length = s.length_since(0)
        return f"{length:.0f} m   width {s.width:.1f} m"

    # --- input ---

    def _world(self, x: float, y: float) -> np.ndarray:
        return self.window.camera.to_world([x, y])

    def _draw_at(self, x: float, y: float) -> None:
        assert self.stroke is not None
        self.mouse = self._world(x, y)
        x, y = float(self.mouse[0]), float(self.mouse[1])
        self.stroke.add(x, y, now=time.perf_counter())

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> bool:
        if self.stroke is None or button != pyglet.window.mouse.LEFT:
            return False  # other buttons pan as usual
        self.pen = True
        self._draw_at(x, y)
        return True

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, mods: int) -> None:
        if not self.pen:
            return
        v = self.window
        # the pen near an edge drags the view along, so long tracks fit in one stroke
        pan_x = EDGE_SPEED * (int(x < EDGE_PX) - int(x > v.width - EDGE_PX))
        pan_y = EDGE_SPEED * (int(y < EDGE_PX) - int(y > v.height - EDGE_PX))
        if pan_x or pan_y:
            v.camera.pan(pan_x, pan_y)
        self._draw_at(x, y)

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> None:
        if self.stroke is None or not self.pen:
            return
        self.pen = False
        self.stroke.let_go(*self._world(x, y))

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> bool:
        if self.stroke is not None:
            self.mouse = self._world(x, y)
        return False

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> bool:
        keys, key = self.window.keys, pyglet.window.key
        if self.stroke is None or not (keys[key.LSHIFT] or keys[key.RSHIFT]):
            return False  # plain wheel zooms
        self.set_width(self.stroke.width + 0.1 * (scroll_y or scroll_x))
        return True

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        if self.stroke is None:
            return False
        key, ctrl = pyglet.window.key, modifiers & pyglet.window.key.MOD_CTRL
        shift = modifiers & pyglet.window.key.MOD_SHIFT
        if ctrl and symbol == key.Z:
            self.stroke.redo() if shift else self.stroke.undo()
        elif ctrl and symbol == key.Y:
            self.stroke.redo()
        elif symbol == key.L:
            self.stroke.close()
        elif symbol in (key.ENTER, key.RETURN):
            self.window.finish_drawing()
        elif symbol == key.ESCAPE:
            self.window.cancel_drawing()
        else:
            return False
        return True

    # --- preview, in world coordinates ---

    def draw(self) -> None:
        """Call with the view matrix set to the world (as the track is drawn)."""
        s = self.stroke
        if s is None:
            return
        scale = self.window.camera.scale
        mouse = (float(self.mouse[0]), float(self.mouse[1])) if self.pen else None
        state = (len(s.controls), s.closed, s.controls[-1:], scale, mouse)
        if state != self.drawn:
            self._build_track(s.curve(mouse), scale)
            self.drawn = state
        self._build_pen(s, scale)
        self.batch.draw()

    def _build_track(self, curve: Curve | None, scale: float) -> None:
        for shape in self.track_shapes:
            shape.delete()
        self.track_shapes = []
        if curve is None:
            return
        px, closed = 1 / scale, curve.closed
        left = geo.offset(curve.points, curve.widths / 2, closed)
        right = geo.offset(curve.points, -curve.widths / 2, closed)
        road, paint = {"batch": self.batch, "group": ROAD}, {"batch": self.batch, "group": PAINT}
        self.track_shapes = [
            Ribbon(left, right, closed, ASPHALT, **road),
            Ribbon.line(curve.points, px, closed, CENTRE, **paint),
            Ribbon.line(left, LINE_PX * px, closed, WALL, **paint),
            Ribbon.line(right, LINE_PX * px, closed, WALL, **paint),
        ]

    def _build_pen(self, s: Stroke, scale: float) -> None:
        # cheap, so redone every frame: where the pen is, how wide, and whether it may go there
        for shape in self.pen_shapes:
            shape.delete()
        self.pen_shapes = []
        px = 1 / scale
        if s.controls and not s.closed:
            (x0, y0), closing = s.controls[0], s.near_start(*self.mouse)
            thickness = (LINE_PX * 2 if closing else LINE_PX) * px
            color = OK if closing else CENTRE
            self.pen_shapes.append(self._ring(x0, y0, s.widths[0] / 2, thickness, color, scale))
            if s.cursor is not None:
                (x1, y1), (x2, y2) = s.controls[-1], s.cursor
                line = shapes.Line(x1, y1, x2, y2, LINE_PX * px, BAD, batch=self.batch, group=PEN)
                self.pen_shapes.append(line)
        if not s.closed:
            color = BAD if s.cursor is not None else OK
            mx, my = float(self.mouse[0]), float(self.mouse[1])
            self.pen_shapes.append(self._ring(mx, my, s.width / 2, LINE_PX * px, color, scale))

    def _ring(
        self,
        x: float,
        y: float,
        radius: float,
        thickness: float,
        color: tuple[int, int, int, int],
        scale: float,
    ) -> shapes.Arc:
        segments = max(16, int(2 * math.pi * radius * scale / 6))
        return shapes.Arc(
            x, y, radius, segments, thickness=thickness, color=color, batch=self.batch, group=PEN
        )
