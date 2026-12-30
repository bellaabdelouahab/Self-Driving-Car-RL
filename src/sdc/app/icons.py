"""Small icons drawn with pyglet shapes, so there are no image files to ship or scale."""

from __future__ import annotations

import math
from typing import Any

Color = tuple[int, int, int, int]
KINDS = (
    "driver",
    "watch",
    "drive",
    "train",
    "tracks",
    "car",
    "settings",
    "pause",
    "play",
    "speed",
    "view",
    "sensors",
    "sensors off",
    "help",
    "close",
    "left",
    "right",
    "down",
    "up",
)


def draw(
    kind: str, cx: float, cy: float, s: float, color: Color, batch: Any, group: Any
) -> list[Any]:
    """Shapes for icon `kind`, centred on (cx, cy) in a box `s` pixels across."""
    from pyglet import shapes, text

    out: list[Any] = []
    kw = {"color": color, "batch": batch, "group": group}
    if kind == "driver":  # a head and shoulders
        out.append(shapes.Circle(cx, cy + 0.22 * s, 0.22 * s, **kw))
        out.append(shapes.Sector(cx, cy - 0.46 * s, 0.42 * s, angle=180, start_angle=0, **kw))
    elif kind == "watch":  # play, in a ring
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
    elif kind == "train":  # rising bars: getting better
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
    elif kind == "car":  # a car from above: body, windscreen, four wheels
        for dx in (-0.3, 0.3):
            for dy in (-0.26, 0.26):
                w = shapes.Rectangle(0, 0, 0.14 * s, 0.24 * s, **kw)
                w.anchor_position = (0.07 * s, 0.12 * s)
                w.position = (cx + dx * s, cy + dy * s)
                out.append(w)
        body = shapes.RoundedRectangle(
            cx - 0.24 * s, cy - 0.48 * s, 0.48 * s, 0.96 * s, radius=0.14 * s, **kw
        )
        out.append(body)
        glass = shapes.Rectangle(cx - 0.16 * s, cy + 0.08 * s, 0.32 * s, 0.16 * s, **kw)
        glass.color = (30, 32, 38, color[3])
        out.append(glass)
    elif kind == "pause":
        for dx in (-0.32, 0.1):
            out.append(shapes.Rectangle(cx + dx * s, cy - 0.38 * s, 0.22 * s, 0.76 * s, **kw))
    elif kind in ("play", "speed"):  # one triangle, or two for faster
        wide = 0.7 if kind == "play" else 0.44
        for x in (cx - 0.3 * s,) if kind == "play" else (cx - 0.46 * s, cx):
            tip = (x + wide * s, cy)
            out.append(shapes.Triangle(x, cy - 0.38 * s, x, cy + 0.38 * s, *tip, **kw))
    elif kind == "view":  # an eye
        out.append(shapes.Ellipse(cx, cy, 0.5 * s, 0.3 * s, **kw))
        out.append(shapes.Circle(cx, cy, 0.17 * s, **{**kw, "color": (30, 32, 38, color[3])}))
        out.append(shapes.Circle(cx, cy, 0.08 * s, **kw))
    elif kind in ("sensors", "sensors off"):  # beams that end on something
        for dx, dy in ((-0.42, 0.2), (0.0, 0.42), (0.42, 0.2)):
            x, y = cx + dx * s, cy + dy * s
            out.append(shapes.Line(cx, cy - 0.42 * s, x, y, thickness=0.07 * s, **kw))
            out.append(shapes.Circle(x, y, 0.11 * s, **kw))
        if kind == "sensors off":
            ends = (cx - 0.46 * s, cy + 0.46 * s, cx + 0.46 * s, cy - 0.46 * s)
            out.append(shapes.Line(*ends, thickness=0.1 * s, **kw))
    elif kind == "close":  # a cross
        a = 0.3 * s
        out.append(shapes.Line(cx - a, cy - a, cx + a, cy + a, thickness=0.12 * s, **kw))
        out.append(shapes.Line(cx - a, cy + a, cx + a, cy - a, thickness=0.12 * s, **kw))
    elif kind in ("left", "right", "down", "up"):  # a chevron pointing that way
        a = 0.22 * s
        turn = {"right": 0, "up": 90, "left": 180, "down": 270}[kind]
        c, n = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        tip = (cx + c * a, cy + n * a)
        for side in (1, -1):
            # the two arms run back from the tip, at right angles to each other
            bx = cx - c * a - side * n * 1.6 * a
            by = cy - n * a + side * c * 1.6 * a
            out.append(shapes.Line(bx, by, *tip, thickness=0.11 * s, **kw))
    else:
        raise ValueError(f"no icon called {kind}")
    return out
