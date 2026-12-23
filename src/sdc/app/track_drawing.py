"""One-stroke track drawing. No pyglet here: the viewer feeds it world points.

The pen leaves control points CONTROL metres apart and steers towards the mouse like a car,
never turning tighter than the width allows, so bends can't fold the walls. The centre line is
a Catmull-Rom curve through the controls, resampled to SPACING; that smoothed line is checked
for running into another part of the track. The pen goes as far as it can, and if it has boxed
itself in it takes back a few metres and goes round. Moving the pen back over the road it just
drew erases that road. Coming back to the start closes the loop.
Closing looks for a road from the end to the start that a car could drive, and may redraw a few
metres at either end to find one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sdc.simulator import geometry as geo
from sdc.simulator.track import MIN_WIDTH, OVERLAP_MARGIN, TrackProblem, TrackSpec, find_problems

SPACING = 0.25  # metres between centre-line points, as generated tracks
CONTROL = 0.6  # metres between control points the mouse leaves
PAUSE = 0.3  # seconds the mouse rests for an undo checkpoint
UNDO_LENGTH = 2.0  # metres of stroke per undo step at most
WIDTH_RANGE = (0.8, 4.0)
MIN_CLOSED_LENGTH = 8.0  # metres; shorter loops can't be driven
TURN_MARGIN = 1.6  # the pen's tightest bend, relative to the fold limit of half the width
MAX_STEPS = 400  # pen steps per mouse move
LAZY = 1.2  # metres the pen trails the mouse, which smooths out a shaky hand
BACKTRACK = 6  # control points the pen may take back to get out of a dead end
ERASE_FROM = 3  # control points back along the road before it counts as erasing, not a shaky hand
ERASE_REACH = 2.0  # road widths behind the end where the pen can erase
CLOSE_TRIM = 12.0  # metres that closing may redraw at each end to find a smooth join
CLOSE_REACH = 2.5  # letting go this many times further out than `near_start` still closes


@dataclass
class Curve:
    points: np.ndarray  # (n, 2) smoothed centre line
    widths: np.ndarray  # (n,)
    closed: bool


@dataclass
class Stroke:
    width: float = 2.0  # applies to the points added from now on
    controls: list[tuple[float, float]] = field(default_factory=list)
    widths: list[float] = field(default_factory=list)
    closed: bool = False
    cursor: tuple[float, float] | None = None  # last refused point, drawn red
    problems: list[TrackProblem] = field(default_factory=list)
    close_error: str = ""  # why the last close() didn't work
    checkpoints: list[int] = field(default_factory=lambda: [0])  # control counts to undo to
    redo_stack: list[tuple[list[tuple[float, float]], list[float]]] = field(default_factory=list)
    before_closing: tuple[list[tuple[float, float]], list[float]] | None = None
    erasing: bool = False
    _mouse: tuple[float, float] | None = None  # where it was last, while the button is down
    _back: bool = False  # the mouse is at the start, and closing was already tried
    _rested_at: float = 0.0
    _moved_at: float = 0.0

    # --- drawing ---

    def set_width(self, width: float) -> None:
        self.width = float(np.clip(width, *WIDTH_RANGE))

    def add(self, x: float, y: float, now: float = 0.0) -> bool:
        """Steer the stroke towards (x, y). False when it can't move (the preview shows red).

        The pen drives like a car: it moves CONTROL at a time and turns towards the mouse no
        tighter than the width allows, so a sharp flick becomes the tightest legal arc instead
        of a fold. Only running into the track stops it; it goes as far as it can.
        """
        if self.closed:
            return True
        p = (float(x), float(y))
        if self._erase_to(p):
            self._moved_at = now
            return True
        if self.near_start(*p):
            self.cursor, self.problems = None, []
            if not self._back:
                self._back = True
                self.close()
            return True
        self._back = False
        if not self.controls:
            self.controls, self.widths = [p], [self.width]
            self._moved_at = now
            return True
        target = np.array(p)
        base = len(self.controls)
        new = self._steer(base, target)
        if not new:
            self._rest(now)
            return True
        self.close_error = ""
        # the longest part of the move that's valid; usually all of it
        keep = len(new)
        problems = blocked = self._problems(base, new)
        while problems and keep:
            keep //= 2
            problems = self._problems(base, new[:keep]) if keep else []
        if not keep:
            # boxed in: take back a little of the line and go round from there instead
            for back in range(1, min(BACKTRACK, base - 1) + 1):
                retry = self._steer(base - back, target)
                if retry and not self._problems(base - back, retry):
                    base, new, keep = base - back, retry, len(retry)
                    break
        if keep < len(new):
            self.cursor, self.problems = p, blocked
        else:
            self.cursor, self.problems = None, []
        if not keep:
            return False
        self.controls = self.controls[:base] + new[:keep]
        self.widths = self.widths[:base] + [self.width] * keep
        self.checkpoints = [c for c in self.checkpoints if c <= base]
        self.redo_stack.clear()
        self.erasing = False
        self._moved_at = now
        if self.length_since(self.checkpoints[-1]) >= UNDO_LENGTH:
            self.checkpoints.append(len(self.controls))
        return keep == len(new)

    def _erase_to(self, p: tuple[float, float]) -> bool:
        """Take the road back to the mouse when it moves back along it. True while the mouse is
        on that road, where the pen has nothing to add."""
        last, self._mouse = self._mouse or p, p
        # a fast mouse skips over road, so follow it in small steps
        steps = max(1, math.ceil(math.dist(last, p) / CONTROL))
        on_road = False
        for spot in np.linspace(last, p, steps + 1)[1:]:
            on_road = self._erase_step(spot)
        return on_road

    def _erase_step(self, spot: np.ndarray) -> bool:
        # only road close behind the end: crossing an older part must not wipe out the rest
        width = self.widths[-1] if self.widths else self.width
        first = max(0, len(self.controls) - 1 - int(ERASE_REACH * width / CONTROL))
        near = np.array(self.controls[first:])
        if len(near) < 2:
            return False
        away = np.hypot(*(near - spot).T)
        nearest = int(np.argmin(away))
        keep = first + nearest + 1
        back = len(self.controls) - keep
        if away[nearest] > width / 2 or back == 0:
            return False
        if back < ERASE_FROM and not self.erasing:
            return True
        controls, widths = self.controls[keep:], self.widths[keep:]
        if self.erasing and self.redo_stack:  # one redo brings back all of it
            more_controls, more_widths = self.redo_stack.pop()
            controls, widths = controls + more_controls, widths + more_widths
        self.redo_stack.append((controls, widths))
        self.controls, self.widths = self.controls[:keep], self.widths[:keep]
        self.checkpoints = [c for c in self.checkpoints if c <= keep]
        self.cursor, self.problems, self.close_error = None, [], ""
        self.erasing = True
        return True

    def min_radius(self) -> float:
        """Tightest bend the pen makes: the inner wall needs width / 2, plus some room."""
        return self.width / 2 * TURN_MARGIN

    def _steer(self, base: int, target: np.ndarray) -> list[tuple[float, float]]:
        """Pen steps from control `base - 1` towards the target."""
        pen = np.array(self.controls[base - 1])
        if base > 1:
            d = pen - np.array(self.controls[base - 2])
            heading = math.atan2(d[1], d[0])
        else:
            d = target - pen
            heading = math.atan2(d[1], d[0])  # the first move sets the direction
        radius = self.min_radius()
        max_turn = 2 * math.asin(min(1.0, CONTROL / (2 * radius)))
        new: list[tuple[float, float]] = []
        while float(np.hypot(*(target - pen))) >= LAZY + CONTROL and len(new) < MAX_STEPS:
            d = target - pen
            want = (math.atan2(d[1], d[0]) - heading + math.pi) % (2 * math.pi) - math.pi
            # inside the tightest circle on that side the pen could only go round in circles:
            # wait there until the mouse moves somewhere it can reach
            side = math.copysign(1.0, want)
            centre = pen + radius * side * np.array([-math.sin(heading), math.cos(heading)])
            if float(np.hypot(*(target - centre))) < radius:
                break
            turn = float(np.clip(want, -max_turn, max_turn))
            heading += turn
            pen = pen + CONTROL * np.array([math.cos(heading), math.sin(heading)])
            new.append((float(pen[0]), float(pen[1])))
        return new

    def _problems(self, base: int, new: list[tuple[float, float]]) -> list[TrackProblem]:
        controls = self.controls[:base] + new
        widths = self.widths[:base] + [self.width] * len(new)
        curve = smooth(controls, widths, closed=False)
        if curve is None:
            return []
        # only the end can have changed: the new points plus the spline's reach back
        along = geo.cumulative_length(curve.points, closed=False)
        start = int(np.searchsorted(along, max(along[-1] - (len(new) + 3) * CONTROL, 0.0)))
        return find_problems(curve.points, curve.widths, closed=False, start=start)

    def _rest(self, now: float) -> None:
        # the mouse stayed put long enough: undo comes back to here
        if now - self._moved_at >= PAUSE and self.checkpoints[-1] != len(self.controls):
            self.checkpoints.append(len(self.controls))

    def pause(self) -> None:
        """The button was released: that's a natural undo point."""
        if self.checkpoints[-1] != len(self.controls):
            self.checkpoints.append(len(self.controls))

    def length_since(self, count: int) -> float:
        tail = self.controls[max(count - 1, 0) :]
        return geo.total_length(np.array(tail), closed=False) if len(tail) > 1 else 0.0

    def near_start(self, x: float, y: float, reach: float = 1.0) -> bool:
        """Close enough to the start to join it, after a loop long enough to drive."""
        if len(self.controls) < 3 or self.length_since(0) < MIN_CLOSED_LENGTH * reach:
            return False
        snap = self.widths[0] + OVERLAP_MARGIN + CONTROL  # before the walls would touch
        return math.hypot(x - self.controls[0][0], y - self.controls[0][1]) < snap * reach

    def let_go(self, x: float, y: float) -> None:
        """The button was released. Stopping a little short of the start still closes the loop."""
        self.pause()
        self.erasing, self._mouse = False, None
        if not self.closed and self.near_start(x, y, CLOSE_REACH) and not self.close():
            self.close_error = ""  # they may not have meant to

    def close(self) -> bool:
        """Join the end to the start, from wherever the end is.

        Each try gives up a bit more of the drawing at one end or both, so the first join that
        works keeps the most of it.
        """
        self.close_error = ""
        if self.closed:
            return True
        length = self.length_since(0)
        if length < MIN_CLOSED_LENGTH:
            self.close_error = f"too short to close: a loop needs {MIN_CLOSED_LENGTH:.0f} m"
            return False
        most = int(min(CLOSE_TRIM, length / 4) / CONTROL)
        cuts = [(end, start) for end in range(0, most + 1, 2) for start in range(0, most + 1, 2)]
        for end, start in sorted(cuts, key=lambda cut: (sum(cut), cut[1])):
            joined = self._join(end, start)
            if joined is not None:
                self.before_closing = (self.controls, self.widths)
                self.controls, self.widths = joined
                self.closed, self.problems, self.cursor = True, [], None
                self.redo_stack.clear()
                return True
        self.close_error = "can't close: there's no room for a road back to the start"
        return False

    def _join(self, end: int, start: int) -> tuple[list[tuple[float, float]], list[float]] | None:
        """The closed track without its last `end` and first `start` controls, if one fits."""
        controls = self.controls[start : len(self.controls) - end]
        widths = self.widths[start : len(self.widths) - end]
        if len(controls) < 4:
            return None
        line = np.array(controls)
        out, home = line[-1] - line[-2], line[1] - line[0]
        radius = max(widths[-1], widths[0]) / 2 * TURN_MARGIN
        for road in roads_between(line[-1], out, line[0], home, radius):
            bridge = [(float(x), float(y)) for x, y in road]
            wide = np.linspace(widths[-1], widths[0], len(bridge) + 2)[1:-1]
            all_widths = widths + [float(w) for w in wide]
            curve = smooth(controls + bridge, all_widths, closed=True)
            if curve and not find_problems(curve.points, curve.widths, closed=True):
                return controls + bridge, all_widths
        return None

    # --- undo ---

    def undo(self) -> bool:
        """Back to the previous pause (or 2 m back). Undoing a closed loop reopens it."""
        if self.closed and self.before_closing is not None:
            self.controls, self.widths = self.before_closing
            self.closed, self._back = False, True
            return True
        if not self.controls:
            return False
        keep = max((c for c in self.checkpoints if c < len(self.controls)), default=0)
        self.redo_stack.append((self.controls[keep:], self.widths[keep:]))
        self.controls, self.widths = self.controls[:keep], self.widths[:keep]
        self.checkpoints = [c for c in self.checkpoints if c <= keep] or [0]
        self.cursor, self.problems = None, []
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        controls, widths = self.redo_stack.pop()
        self.controls += controls
        self.widths += widths
        self.checkpoints.append(len(self.controls))
        return True

    # --- results ---

    def curve(self, mouse: tuple[float, float] | None = None) -> Curve | None:
        """The road so far. With the mouse given, it also reaches part of the way to the next
        control point, so on screen it grows smoothly instead of a step at a time."""
        controls, widths = self.controls, self.widths
        if mouse is not None and len(controls) > 1 and not self.closed and self.cursor is None:
            (x0, y0), (x1, y1) = controls[-2:]
            heading = math.atan2(y1 - y0, x1 - x0)
            want = math.atan2(mouse[1] - y1, mouse[0] - x1)
            turn = (want - heading + math.pi) % (2 * math.pi) - math.pi
            step = min(math.dist(controls[-1], mouse) - LAZY, CONTROL)
            if step > 0.05 and abs(turn) < math.pi / 2:
                most = step / self.min_radius()
                heading += min(max(turn, -most), most)
                tip = (x1 + step * math.cos(heading), y1 + step * math.sin(heading))
                controls, widths = [*controls, tip], [*widths, self.width]
        return smooth(controls, widths, self.closed)

    def to_spec(self, track_id: str) -> TrackSpec:
        curve = self.curve()
        if curve is None:
            raise ValueError("nothing drawn yet")
        return TrackSpec(
            id=track_id,
            centerline=[(float(x), float(y)) for x, y in curve.points],
            width=[float(w) for w in curve.widths],
            closed=curve.closed,
        )

    @classmethod
    def continue_from(cls, spec: TrackSpec) -> Stroke:
        """Reopen a saved open track for more drawing, from its end."""
        if spec.closed:
            raise ValueError("only open tracks can be continued")
        points = np.array(spec.centerline)
        every = max(1, round(CONTROL / SPACING))
        idx = list(range(0, len(points), every))
        if idx[-1] != len(points) - 1:
            idx.append(len(points) - 1)
        stroke = cls(width=spec.width[-1])
        stroke.controls = [(float(x), float(y)) for x, y in points[idx]]
        stroke.widths = [float(spec.width[i]) for i in idx]
        stroke.checkpoints = [0, len(stroke.controls)]
        return stroke


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def roads_between(
    a: np.ndarray, leaving: np.ndarray, b: np.ndarray, arriving: np.ndarray, radius: float
) -> list[np.ndarray]:
    """Ways to drive from `a` to `b`, shortest first, as points CONTROL apart without the ends.

    Leaves and arrives in the given directions. First a gentle curve, which looks best where it
    fits. Then a turn, a straight and a turn, the shortest way for a car (a Dubins path).
    """
    gap = float(np.hypot(*(b - a)))
    steps = max(2, round(1.1 * gap / CONTROL))
    t = (np.arange(1, steps) / steps)[:, None]
    gentle = (
        (2 * t**3 - 3 * t**2 + 1) * a
        + (t**3 - 2 * t**2 + t) * gap * unit(leaving)
        + (3 * t**2 - 2 * t**3) * b
        + (t**3 - t**2) * gap * unit(arriving)
    )
    found = []
    from_yaw, to_yaw = (math.atan2(d[1], d[0]) for d in (leaving, arriving))
    for first in (1, -1):  # turning left or right
        for second in (1, -1):
            c1 = a + first * radius * np.array([-math.sin(from_yaw), math.cos(from_yaw)])
            c2 = b + second * radius * np.array([-math.sin(to_yaw), math.cos(to_yaw)])
            apart = float(np.hypot(*(c2 - c1)))
            if first != second and apart < 2 * radius:
                continue  # the two circles overlap: no straight crosses between them
            yaw = math.atan2(*(c2 - c1)[::-1])
            if first != second:
                yaw += first * math.asin(2 * radius / apart)
                apart = math.sqrt(apart**2 - 4 * radius**2)
            turn1 = first * ((first * (yaw - from_yaw)) % (2 * math.pi))
            turn2 = second * ((second * (to_yaw - yaw)) % (2 * math.pi))
            found.append((radius * (abs(turn1) + abs(turn2)) + apart, turn1, apart, turn2))
    roads = [gentle]
    for length, turn1, straight, turn2 in sorted(found):
        steps = max(2, round(length / CONTROL))
        along = np.arange(1, steps) * length / steps
        arc1, arc2 = radius * abs(turn1), radius * abs(turn2)
        # drive it in small steps, adding up where each one goes
        fine = np.linspace(0, length, 8 * steps + 1)
        middle = (fine[1:] + fine[:-1]) / 2
        turned1 = np.clip(middle / max(arc1, 1e-9), 0, 1)
        turned2 = np.clip((middle - arc1 - straight) / max(arc2, 1e-9), 0, 1)
        heading = from_yaw + turn1 * turned1 + turn2 * turned2
        moves = np.column_stack([np.cos(heading), np.sin(heading)]) * length / (8 * steps)
        path = np.vstack([a, a + np.cumsum(moves, axis=0)])
        roads.append(np.column_stack([np.interp(along, fine, path[:, k]) for k in (0, 1)]))
    return roads


def smooth(controls: list[tuple[float, float]], widths: list[float], closed: bool) -> Curve | None:
    """The centre line through the control points, about SPACING apart, with widths along it."""
    if len(controls) < 2:
        return None
    ctrl = np.array(controls)
    samples = max(1, math.ceil(CONTROL / SPACING))
    dense = geo.catmull_rom(ctrl, samples, closed)
    points = geo.resample(dense, SPACING, closed)
    # carry the widths over by arc length along the control polygon
    at_ctrl = geo.cumulative_length(ctrl, closed)
    at_pts = geo.cumulative_length(points, closed)
    frac = at_pts[: len(points)] / max(at_pts[-1], 1e-9)
    ctrl_frac = at_ctrl[: len(ctrl)] / max(at_ctrl[-1], 1e-9)
    w = np.interp(frac, ctrl_frac, np.asarray(widths, dtype=float))
    return Curve(points, np.maximum(w, MIN_WIDTH), closed)
