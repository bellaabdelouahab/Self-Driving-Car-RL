"""Small icons drawn with pyglet shapes, so there are no image files to ship or scale."""

from __future__ import annotations

import math
from typing import Any

Color = tuple[int, int, int, int]
KINDS = ("watch", "drive", "teach", "tracks", "settings", "help")


def draw(
    kind: str, cx: float, cy: float, s: float, color: Color, batch: Any, group: Any
) -> list[Any]:
    """Shapes for icon `kind`, centred on (cx, cy) in a box `s` pixels across."""
    from pyglet import shapes, text

    out: list[Any] = []
    kw = {"color": color, "batch": batch, "group": group}
    if kind == "watch":  # play, in a ring
        out.append(shapes.Arc(cx, cy, 0.48 * s, thickness=0.09 * s, **kw))
        out.append(
            shapes.Triangle(
                cx - 0.16 * s, cy - 0.24 * s, cx - 0.16 * s, cy + 0.24 * s, cx + 0.26 * s, cy, **kw
            )
        )
    elif kind == "drive":  # a steering wheel
        out.append(shapes.Arc(cx, cy, 0.44 * s, thickness=0.11 * s, **kw))
        out.append(shapes.Circle(cx, cy, 0.12 * s, **kw))
        out.append(shapes.Line(cx - 0.44 * s, cy, cx + 0.44 * s, cy, thickness=0.1 * s, **kw))
        out.append(shapes.Line(cx, cy, cx, cy - 0.44 * s, thickness=0.1 * s, **kw))
    elif kind == "teach":  # rising bars: getting better
        for k, h in enumerate((0.38, 0.64, 0.92)):
            x = cx - 0.46 * s + k * 0.34 * s
            out.append(shapes.Rectangle(x, cy - 0.46 * s, 0.24 * s, h * s, **kw))
    elif kind == "tracks":  # a chequered flag
        pole = cx - 0.36 * s
        out.append(shapes.Line(pole, cy - 0.5 * s, pole, cy + 0.5 * s, thickness=0.08 * s, **kw))
        size = 0.2 * s
        for row in range(2):
            for col in range(4):
                if (row + col) % 2 == 0:
                    x, y = pole + col * size, cy + 0.1 * s + row * size
                    out.append(shapes.Rectangle(x, y, size, size, **kw))
        out.append(shapes.Box(pole, cy + 0.1 * s, 4 * size, 2 * size, thickness=0.05 * s, **kw))
    elif kind == "settings":  # a gear
        out.append(shapes.Arc(cx, cy, 0.27 * s, thickness=0.15 * s, **kw))
        for k in range(8):
            a = k * math.tau / 8
            tooth = shapes.Rectangle(0, 0, 0.17 * s, 0.2 * s, **kw)
            tooth.anchor_position = (0.085 * s, 0.1 * s)
            tooth.position = (cx + 0.38 * s * math.cos(a), cy + 0.38 * s * math.sin(a))
            tooth.rotation = -math.degrees(a)
            out.append(tooth)
    elif kind == "help":
        out.append(shapes.Arc(cx, cy, 0.48 * s, thickness=0.09 * s, **kw))
        out.append(
            text.Label(
                "?",
                x=cx,
                y=cy,
                font_size=0.5 * s,
                dpi=72,
                weight="bold",
                anchor_x="center",
                anchor_y="center",
                **kw,
            )
        )
    else:
        raise ValueError(f"no icon called {kind}")
    return out
