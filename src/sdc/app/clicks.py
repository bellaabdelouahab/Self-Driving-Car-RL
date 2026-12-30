"""Routes key and mouse events through layers, first come first served.

The order is: focused text field, open panel, active tool, camera, global shortcuts. A layer
handles an event by returning True from the matching method (`on_key_press`, `on_mouse_press`,
...); layers without the method are skipped. Whoever takes a mouse press also gets the drags
and the release that follow, so a slider keeps tracking even when the mouse leaves it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pyglet

if TYPE_CHECKING:
    from sdc.app.window import Window

MOUSE_FOLLOW = ("on_mouse_drag", "on_mouse_release")


class InputRouter:
    def __init__(self, *layers: Any) -> None:
        self.layers = list(layers)
        self.captured: Any = None

    def dispatch(self, event: str, *args: Any) -> bool:
        if event in MOUSE_FOLLOW and self.captured is not None:
            layer = self.captured
            if event == "on_mouse_release":
                self.captured = None
            handler = getattr(layer, event, None)
            if handler is not None:
                handler(*args)
            return True
        for layer in self.layers:
            handler = getattr(layer, event, None)
            if handler is not None and handler(*args):
                if event == "on_mouse_press":
                    self.captured = layer
                return True
        return False


class CameraControls:
    """Input layer: wheel zooms at the cursor, a drag on the world pans."""

    def __init__(self, window: Window) -> None:
        self.window = window

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> bool:
        self.window.pick_car(x, y)
        return True  # take the press so the drag that follows comes here

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, *_: int) -> None:
        self.window.camera.pan(dx, dy)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> bool:
        self.window.camera.zoom_at(1.15**scroll_y, x, y)
        return True


class Shortcuts:
    """Input layer: global keys, last in line."""

    def __init__(self, window: Window) -> None:
        self.window = window

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        w, key = self.window, pyglet.window.key
        actions = {
            key.P: lambda: w.set_paused(not w.paused),
            key.TAB: w.next_car,
            key.N: w.next_track,
            key.D: w.start_drawing,
            key.F: w.fit,
            key.S: lambda: w.world.set_sensors(not w.world.show_sensors),
            key.C: lambda: w.follow(not w.camera.following),
            key.V: lambda: w.chase(not w.camera.chasing),
            key.ESCAPE: w.close,
        }
        if symbol not in actions:
            return False
        actions[symbol]()
        return True
