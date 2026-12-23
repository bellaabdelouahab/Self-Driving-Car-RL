"""Text that stays on whole pixels. Between two pixels, a row of its dots goes missing."""

from __future__ import annotations

from pyglet.text import Label


class CrispLabel(Label):
    @property
    def x(self) -> float:
        return super().x

    @x.setter
    def x(self, x: float) -> None:
        self.position = (x, self.y, 0)

    @property
    def y(self) -> float:
        return super().y

    @y.setter
    def y(self, y: float) -> None:
        self.position = (self.x, y, 0)

    @property
    def position(self) -> tuple[float, float, float]:
        return super().position

    @position.setter
    def position(self, position: tuple[float, float, float]) -> None:
        x, y, z = position
        self._set_position((round(x), round(y), z))
