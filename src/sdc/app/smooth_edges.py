"""Smooth slanted edges: draw to a picture with several samples per pixel, then copy it to the
window. Asking for a window that does this itself fails on some computers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from pyglet import gl
from pyglet.image.buffer import Framebuffer, Renderbuffer

SAMPLES = 8  # or as many as the graphics card can


class SmoothEdges:
    def __init__(self) -> None:
        most = gl.GLint()
        gl.glGetIntegerv(gl.GL_MAX_SAMPLES, most)
        self.samples = min(SAMPLES, most.value)
        self.size = (0, 0)
        self.picture: Framebuffer | None = None
        self.colors: Renderbuffer | None = None

    @contextmanager
    def drawing(self, width: int, height: int) -> Iterator[None]:
        """What's drawn inside the `with` ends up in the window, smoothed. The size is in
        framebuffer pixels."""
        if self.samples < 2 or min(width, height) < 1:
            yield
            return
        if self.size != (width, height):
            self._make(width, height)
        assert self.picture is not None
        self.picture.bind()
        try:
            yield
        finally:
            area = (0, 0, width, height)
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.picture.id)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, 0)
            gl.glBlitFramebuffer(*area, *area, gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

    def _make(self, width: int, height: int) -> None:
        if self.picture is not None and self.colors is not None:
            self.picture.delete()
            self.colors.delete()
        self.size = (width, height)
        self.colors = Renderbuffer(width, height, gl.GL_RGBA8, self.samples)
        self.picture = Framebuffer()
        self.picture.attach_renderbuffer(self.colors)
