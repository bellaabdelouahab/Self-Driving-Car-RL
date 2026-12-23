"""A long strip between two edges, such as a road or a painted line, drawn in one go."""

from __future__ import annotations

from typing import Any

import numpy as np
from pyglet import shapes

from sdc.app.widgets import Color
from sdc.simulator import geometry as geo


class Ribbon(shapes.ShapeBase):
    def __init__(
        self,
        left: np.ndarray,
        right: np.ndarray,
        closed: bool,
        color: Color,
        batch: Any = None,
        group: Any = None,
    ) -> None:
        if closed:
            left, right = np.vstack([left, left[:1]]), np.vstack([right, right[:1]])
        # two triangles between each pair of neighbouring points
        corners = [left[:-1], right[:-1], left[1:], left[1:], right[:-1], right[1:]]
        self._corners = np.stack(corners, axis=1).reshape(-1)
        self._rgba = color
        super().__init__(len(self._corners) // 2, batch=batch, group=group)

    @classmethod
    def line(
        cls,
        points: np.ndarray,
        thickness: float,
        closed: bool,
        color: Color,
        **where: Any,
    ) -> Ribbon:
        """A line through the points."""
        side = thickness / 2
        edges = geo.offset(points, side, closed), geo.offset(points, -side, closed)
        return cls(*edges, closed, color, **where)

    def _create_vertex_list(self) -> None:
        count = self._num_verts
        self._vertex_list: Any = self._program.vertex_list(
            count,
            self._draw_mode,
            self._batch,  # type: ignore[arg-type]
            self._group,  # type: ignore[arg-type]
            position=("f", self._corners.tolist()),
            colors=("Bn", self._rgba * count),
            translation=("f", (0.0, 0.0) * count),
        )

    def _update_vertices(self) -> None:
        self._vertex_list.position[:] = self._corners.tolist()
