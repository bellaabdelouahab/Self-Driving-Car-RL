"""Things on the track that aren't walls: a box, a cone, a person. The LiDAR sees them and
touching one is a crash, but they aren't part of the track's shape, so a driver can't learn
where they are, only how to handle them. With a speed they walk about, turning at random,
back the way they came as often as not. With `crossing` they are people crossing the road:
see `lay_people`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from sdc.settings import Settings, SettingsError
from sdc.simulator.geometry import Array
from sdc.simulator.track import Track


@dataclass(frozen=True)
class ObstacleSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    per_10m: float = 0.0  # obstacles per 10 m of track; 0 = none
    radius: tuple[float, float] = (0.15, 0.35)  # metres
    every_seconds: float = 10.0  # a new layout this often, so none is learnt by heart
    clear: float = 4.0  # metres kept free around every car when a layout is drawn
    speed: tuple[float, float] = (0.0, 0.0)  # m/s each obstacle walks at; 0 = standing
    turn_seconds: float = 2.0  # on average, how long one walks before picking a new heading
    # people who cross the road, wait at its edge and cross back, instead of wandering about
    crossing: bool = False
    wait: tuple[float, float] = (1.0, 5.0)  # seconds they stand at the edge
    look_ahead: float = 2.0  # seconds away a car must be for someone to step onto the road

    def validate(self) -> None:
        if self.per_10m < 0 or self.every_seconds <= 0 or self.clear < 0:
            raise SettingsError("obstacles: per_10m and clear >= 0, every_seconds > 0")
        if not 0 < self.radius[0] <= self.radius[1]:
            raise SettingsError("obstacles radius must be 0 < low <= high")
        if not 0 <= self.speed[0] <= self.speed[1] or self.turn_seconds <= 0:
            raise SettingsError("obstacles: speed 0 <= low <= high, turn_seconds > 0")
        if not 0 <= self.wait[0] <= self.wait[1] or self.look_ahead < 0:
            raise SettingsError("obstacles: wait 0 <= low <= high, look_ahead >= 0")
        if self.crossing and self.speed[0] <= 0:
            raise SettingsError("obstacles: people crossing need a speed")


def lay_obstacles(
    track: Track,
    count: int,
    radius: tuple[float, float],
    rng: np.random.Generator,
    avoid: Array | None = None,
    clear: float = 4.0,
    gap: float = 1.5,
    passage: float = 0.9,
) -> Array:
    """(count, 3) discs of x, y, radius, each pushed to one side so a car can pass on the
    other, none within `clear` metres of the `avoid` points (k, 2), and at least `gap` metres
    apart edge to edge: two on opposite sides could otherwise close the road. Beside each one
    the road stays `passage` metres wide, or it isn't laid."""
    avoid = np.zeros((0, 2)) if avoid is None else np.asarray(avoid).reshape(-1, 2)
    discs: list[tuple[float, float, float]] = []
    tries = 0
    while len(discs) < count and tries < 20 * count:
        tries += 1
        s = float(rng.uniform(0, track.length))
        pose = track.pose_at(s)
        half = float(np.interp(s, track._s[: len(track.width)], track.width)) / 2
        r = float(rng.uniform(*radius))
        # the gap is on the other side; pushed further out if that leaves too little road
        offset = max(half * 0.4, passage + r - half)
        if offset > half - r:
            continue  # the road is too narrow here for this one
        side = float(rng.choice([-1.0, 1.0])) * offset
        x = pose.x - math.sin(pose.yaw) * side
        y = pose.y + math.cos(pose.yaw) * side
        if len(avoid) and np.hypot(avoid[:, 0] - x, avoid[:, 1] - y).min() < clear:
            continue
        if discs:
            d = np.asarray(discs)
            if (np.hypot(d[:, 0] - x, d[:, 1] - y) - d[:, 2] - r).min() < gap:
                continue
        discs.append((x, y, r))
    return np.array(discs, dtype=np.float64).reshape(-1, 3)


def headings(speed: tuple[float, float], rng: np.random.Generator, k: int) -> Array:
    """(k, 2) velocities: a random direction at a speed from the range."""
    angle = rng.uniform(-math.pi, math.pi, k)
    v = rng.uniform(*speed, k)
    return np.column_stack([v * np.cos(angle), v * np.sin(angle)])


def walk(
    track: Track,
    discs: Array,
    velocity: Array,
    s: ObstacleSettings,
    dt: float,
    rng: np.random.Generator,
) -> None:
    """Move the discs one step in place; one that would touch a wall turns back instead, and
    now and then one picks a new heading, back the way it came as often as not."""
    if len(discs) == 0 or s.speed[1] == 0:
        return
    turning = rng.random(len(discs)) < dt / s.turn_seconds
    velocity[turning] = headings(s.speed, rng, int(turning.sum()))
    ahead = discs[:, :2] + velocity * dt
    blocked = track.distance(ahead) < discs[:, 2]
    velocity[blocked] *= -1
    discs[~blocked, :2] = ahead[~blocked]


# --- people crossing the road ---

# one row per person: a point of the centre line and the direction they cross in, how far they
# can go each way from it, where they are between the two, which way they walk (1 or -1), the
# seconds left to wait, their pace, how long they wait, metres along the track, and their size
PERSON = ("x", "y", "across_x", "across_y", "low", "high", "at", "way", "waiting", "pace",
          "wait", "s", "radius")  # fmt: skip
X, Y, ACROSS_X, ACROSS_Y, LOW, HIGH, AT, WAY, WAITING, PACE, WAIT, S, RADIUS = range(len(PERSON))
CROSSING_ANGLE = math.radians(20)  # nobody crosses exactly square to the road
KERB = 0.02  # metres someone waiting keeps to the wall
CROSSING_WIDTH = 1.5  # metres of road; narrower, a car couldn't pass someone halfway over
ARM_LENGTH = 0.75  # metres from the middle of a car at which someone stops walking into it


def lay_people(
    track: Track,
    count: int,
    s: ObstacleSettings,
    rng: np.random.Generator,
    avoid: Array | None = None,
) -> Array:
    """(count, len(PERSON)) people, some on the road and some waiting at its edge, none
    starting within `s.clear` metres of the `avoid` points (k, 2)."""
    avoid = np.zeros((0, 2)) if avoid is None else np.asarray(avoid).reshape(-1, 2)
    people: list[list[float]] = []
    reach = np.arange(0.0, 4.0, 0.02)
    for _ in range(20 * count):
        if len(people) == count:
            break
        at, r = float(rng.uniform(0, track.length)), float(rng.uniform(*s.radius))
        pose = track.pose_at(at)
        angle = pose.yaw + math.pi / 2 + rng.uniform(-CROSSING_ANGLE, CROSSING_ANGLE)
        across = np.array([math.cos(angle), math.sin(angle)])
        middle = np.array([pose.x, pose.y])
        room = []
        for side in (-1, 1):
            free = track.distance(middle + side * reach[:, None] * across) > r + KERB
            room.append(reach[int(np.argmin(free)) - 1] if not free.all() else reach[-1])
        if room[0] + room[1] < CROSSING_WIDTH - 2 * r:
            continue
        if any(abs((at - p[S] + track.length / 2) % track.length - track.length / 2) < 1.5
               for p in people):  # fmt: skip
            continue
        way = float(rng.choice([-1.0, 1.0]))
        wait = float(rng.uniform(*s.wait))
        if rng.random() < 0.5:  # waiting at an edge
            where, waiting = (-room[0] if way > 0 else room[1]), float(rng.uniform(0, wait))
        else:
            where, waiting = float(rng.uniform(-room[0], room[1])), 0.0
        x, y = middle + across * where
        if len(avoid) and np.hypot(avoid[:, 0] - x, avoid[:, 1] - y).min() < s.clear:
            continue
        pace = float(rng.uniform(*s.speed))
        people.append([*middle, *across, -room[0], room[1], where, way, waiting, pace, wait, at, r])
    return np.array(people, dtype=np.float64).reshape(-1, len(PERSON))


def where_people_are(people: Any, xp: Any = np) -> Any:
    """Their discs (..., 3). `xp` is NumPy, or JAX's copy of it."""
    at = people[..., AT]
    return xp.stack(
        [
            people[..., X] + people[..., ACROSS_X] * at,
            people[..., Y] + people[..., ACROSS_Y] * at,
            people[..., RADIUS],
        ],
        axis=-1,
    )


def car_coming(people: Any, s: Any, way: Any, speed: Any, length: Any, look_ahead: float) -> Any:
    """Whether a car `s` metres along the track reaches each person within `look_ahead`
    seconds. A crawling car counts as doing 1 m/s."""
    ahead = ((people[..., S] - s) * way) % length
    return ahead < speed.clip(1.0) * look_ahead


def cross(people: Any, coming: Any, car: tuple[Any, Any], dt: float, xp: Any = np) -> Any:
    """Everyone one step on. Nobody steps off the edge while a car is `coming`, and nobody
    walks into the side of one: `car` is the nearest car's x and y for each of them."""
    at, way, waiting = people[..., AT], people[..., WAY], people[..., WAITING]
    # those waiting: the time runs down, and at the end they look before they go
    leaving = (waiting <= dt) & ~coming
    left = xp.where(leaving, 0.0, xp.maximum(waiting - dt, dt))
    # those walking
    step = way * people[..., PACE] * dt
    dx = people[..., X] + people[..., ACROSS_X] * at - car[0]
    dy = people[..., Y] + people[..., ACROSS_Y] * at - car[1]
    towards = (dx * people[..., ACROSS_X] + dy * people[..., ACROSS_Y]) * step < 0
    blocked = towards & (dx * dx + dy * dy < ARM_LENGTH**2)
    moved = xp.clip(xp.where(blocked, at, at + step), people[..., LOW], people[..., HIGH])
    arrived = xp.where(way > 0, moved >= people[..., HIGH], moved <= people[..., LOW])

    stands = waiting > 0
    new = {
        AT: xp.where(stands, at, moved),
        WAY: xp.where(~stands & arrived, -way, way),
        WAITING: xp.where(stands, left, xp.where(arrived, people[..., WAIT], 0.0)),
    }
    return xp.stack([new.get(i, people[..., i]) for i in range(len(PERSON))], axis=-1)
