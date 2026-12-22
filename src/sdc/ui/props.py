"""Top-down pictures for obstacles: cones, tyre stacks, oil drums, straw bales, parked cars and
people, drawn with numpy. Each picture fits inside its obstacle's collision disc, so scaling it
to the disc's radius never shows more than the physics hits. Shadows are separate pictures,
so the viewer can offset them the same way for every prop, whichever way the prop turns."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import ndimage

SIZE = 128  # pixels across
ROOM = 1.25  # the image is this many disc diameters wide, leaving room for outline and blur
PX = 2 * ROOM / SIZE  # one pixel, in disc radii
KINDS = ("cone", "tyre", "tyres", "barrel", "barrels", "bales", "car")
CAR_COLOURS = ((40, 90, 170), (230, 230, 226), (34, 34, 38), (220, 170, 30), (60, 130, 80))
DRUM_COLOURS = ((196, 44, 36), (232, 112, 28), (40, 90, 170))
SHIRTS = ((200, 60, 50), (50, 110, 190), (240, 190, 50), (70, 150, 90), (150, 90, 170))
OUTLINE = (22, 22, 24)
# three circles packed in the unit disc: their radius and where their centres sit
TRIO_R = 1 / (1 + 2 / math.sqrt(3))
TRIO = [
    ((1 - TRIO_R) * math.cos(a), (1 - TRIO_R) * math.sin(a))
    for a in (math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 + 4 * math.pi / 3)
]


def pick(index: int, radius: float, low: float, high: float, kinds: tuple[str, ...]) -> str:
    """The prop for an obstacle: small discs get the theme's small props, big ones its big
    props, and the index nudges neighbours apart so a row of equal discs isn't all one thing."""
    frac = (radius - low) / (high - low) if high > low else 0.5
    slot = min(int(frac * len(kinds)), len(kinds) - 1)
    if index % 3 == 2 and 0 < slot < len(kinds) - 1:
        slot += 1 if index % 2 else -1
    return kinds[slot]


def _grid() -> tuple[np.ndarray, np.ndarray]:
    """Pixel centres in disc radii: (0, 0) the middle, 1 the collision edge; y up, x forward."""
    c = ((np.arange(SIZE) + 0.5) / SIZE * 2 - 1) * ROOM
    return np.meshgrid(c, c[::-1], indexing="xy")


def _disc(r: np.ndarray, radius: float) -> np.ndarray:
    return np.clip((radius - r) / PX + 0.5, 0, 1)


def _ring(r: np.ndarray, outer: float, inner: float) -> np.ndarray:
    return _disc(r, outer) * (1 - _disc(r, inner))


def _box(x: np.ndarray, y: np.ndarray, hx: float, hy: float, round_: float) -> np.ndarray:
    """Coverage of a rounded rectangle centred on the origin."""
    qx, qy = np.abs(x) - hx + round_, np.abs(y) - hy + round_
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    return np.clip((round_ - outside) / PX + 0.5, 0, 1)


class _Canvas:
    def __init__(self) -> None:
        self.rgb = np.zeros((SIZE, SIZE, 3), np.float32)
        self.alpha = np.zeros((SIZE, SIZE), np.float32)

    def paint(self, colour: object, cover: np.ndarray) -> None:
        c = np.broadcast_to(np.asarray(colour, np.float32), self.rgb.shape)
        self.rgb += (c - self.rgb) * cover[..., None]
        self.alpha = np.maximum(self.alpha, cover)

    def image(self) -> np.ndarray:
        """RGBA, row 0 at the bottom, with a thin dark outline so it stands off the road."""
        ring = np.clip(ndimage.maximum_filter(self.alpha, 3) - self.alpha, 0, 1)
        a = self.alpha + ring * (1 - self.alpha)
        rgb = self.rgb * self.alpha[..., None] + np.asarray(OUTLINE) * ring[..., None]
        rgb /= np.maximum(a, 1e-6)[..., None]
        out = np.empty((SIZE, SIZE, 4), np.uint8)
        out[..., :3] = np.clip(rgb, 0, 255)
        out[..., 3] = np.clip(a * 255, 0, 255)
        return out[::-1].copy()


def _tyre(cv: _Canvas, x: np.ndarray, y: np.ndarray, cx: float, cy: float, s: float) -> None:
    """One tyre stack seen from above, centred at (cx, cy), `s` its radius."""
    r = np.hypot(x - cx, y - cy)
    angle = np.arctan2(y - cy, x - cx)
    grooves = 1 + 0.3 * (np.sin(angle * 28) > 0.3)
    cv.paint((24, 24, 26), _disc(r, s))
    cv.paint(np.stack([66 * grooves] * 3, -1), _ring(r, 0.94 * s, 0.76 * s))  # tread
    cv.paint((36, 36, 39), _ring(r, 0.76 * s, 0.5 * s))  # sidewall
    cv.paint((8, 8, 9), _disc(r, 0.48 * s))  # the hole
    cv.paint((20, 20, 22), _disc(np.hypot(x - cx - 0.1 * s, y - cy + 0.1 * s), 0.3 * s))


def _drum(
    cv: _Canvas, x: np.ndarray, y: np.ndarray, cx: float, cy: float, s: float, colour: object
) -> None:
    """An oil drum from above: rolled rim, a raised ring, a bung."""
    base = np.asarray(colour, np.float32)
    r = np.hypot(x - cx, y - cy)
    light = (1 + 0.18 * ((y - cy) - (x - cx)) / s)[..., None]  # lit from the top left
    cv.paint(base * 0.7, _disc(r, s))
    cv.paint(base * light, _disc(r, 0.9 * s))
    cv.paint(base * 1.25, _ring(r, 0.9 * s, 0.82 * s))  # rim catches the light
    cv.paint(base * 0.75, _ring(r, 0.62 * s, 0.56 * s))
    cv.paint(base * 1.15, _ring(r, 0.56 * s, 0.52 * s))
    bung = np.hypot(x - cx - 0.42 * s, y - cy - 0.38 * s)
    cv.paint((200, 200, 200), _disc(bung, 0.13 * s))
    cv.paint((90, 90, 90), _disc(bung, 0.07 * s))


@lru_cache(maxsize=64)
def prop_image(kind: str, variant: int = 0) -> np.ndarray:
    """(SIZE, SIZE, 4) uint8 RGBA, rows bottom-up, facing +x. `variant` picks a colour."""
    x, y = _grid()
    r = np.hypot(x, y)
    cv = _Canvas()
    if kind == "cone":
        cv.paint((30, 30, 32), _box(x, y, 0.7, 0.7, 0.16))  # square rubber base
        cv.paint((236, 100, 16), _disc(r, 0.58))
        cv.paint((250, 250, 246), _ring(r, 0.44, 0.31))  # reflective band
        cv.paint((252, 126, 30), _disc(r, 0.31))
        cv.paint((255, 170, 80), _disc(np.hypot(x + 0.06, y - 0.06), 0.14))
        cv.paint((40, 24, 10), _disc(r, 0.06))
    elif kind == "tyre":
        _tyre(cv, x, y, 0, 0, 1.0)
    elif kind == "tyres":
        for cx, cy in TRIO:
            _tyre(cv, x, y, cx, cy, TRIO_R)
    elif kind == "barrel":
        _drum(cv, x, y, 0, 0, 1.0, DRUM_COLOURS[variant % 2])
    elif kind == "barrels":
        for k, (cx, cy) in enumerate(TRIO):
            _drum(cv, x, y, cx, cy, TRIO_R, DRUM_COLOURS[(variant + k) % len(DRUM_COLOURS)])
    elif kind == "bales":
        # two rectangular straw bales side by side, the pair inscribed in the disc
        rng = np.random.default_rng(variant)
        fibre = ndimage.gaussian_filter1d(rng.normal(0, 1, (SIZE, SIZE)), 4, axis=1)
        fibre /= fibre.std()
        straw = np.array([214.0, 174.0, 86.0]) * (1 + 0.07 * fibre)[..., None]
        for cy in (-0.28, 0.28):
            box = _box(x, y - cy, 0.76, 0.26, 0.05)
            cv.paint(straw, box)
            cv.paint((170, 130, 54), box * (1 - _box(x, y - cy, 0.72, 0.22, 0.04)))  # cut ends
            for tx in (-0.38, 0.38):  # twine
                cv.paint((110, 66, 38), box * _box(x - tx, y - cy, 0.02, 0.3, 0.0))
    elif kind == "car":
        body = np.asarray(CAR_COLOURS[variant % len(CAR_COLOURS)], np.float32)
        hx, hy = 0.9, 0.4
        for wx in (-0.52, 0.52):
            for wy in (-0.41, 0.41):
                cv.paint((16, 16, 18), _box(x - wx, y - wy, 0.15, 0.06, 0.03))
        cv.paint(body * 0.72, _box(x, y, hx, hy, 0.16))
        cv.paint(body, _box(x, y, hx - 0.04, hy - 0.04, 0.13))
        glass = (52, 70, 90)
        cv.paint(glass, _box(x - 0.08, y, 0.48, hy - 0.08, 0.08))  # cabin glass
        cv.paint(body * 1.1, _box(x - 0.1, y, 0.26, hy - 0.1, 0.06))  # roof
        for side in (-0.26, 0.26):
            cv.paint((250, 240, 190), _box(x + 0.86, y - side, 0.03, 0.07, 0.02))  # headlights
            cv.paint((210, 30, 30), _box(x - 0.87, y - side, 0.02, 0.06, 0.01))  # tail lights
    elif kind in ("person", "person_b"):
        shirt = np.asarray(SHIRTS[variant % len(SHIRTS)], np.float32)
        step = 0.42 if kind == "person" else -0.42
        cv.paint((40, 40, 50), _box(x - step, y - 0.2, 0.16, 0.1, 0.08))  # feet
        cv.paint((40, 40, 50), _box(x + step, y + 0.2, 0.16, 0.1, 0.08))
        cv.paint(shirt * 0.8, _box(x + step * 0.6, y - 0.78, 0.12, 0.1, 0.08))  # arms swing
        cv.paint(shirt * 0.8, _box(x - step * 0.6, y + 0.78, 0.12, 0.1, 0.08))
        cv.paint(shirt, _box(x, y, 0.3, 0.78, 0.28))  # shoulders
        cv.paint(shirt * 1.12, _box(x + 0.05, y, 0.18, 0.55, 0.16))
        cv.paint((70, 48, 30), _disc(np.hypot(x - 0.06, y), 0.36))  # hair
        cv.paint((222, 180, 140), _disc(np.hypot(x - 0.24, y), 0.14))  # face, looking ahead
    else:
        raise ValueError(f"unknown prop '{kind}'")
    return cv.image()


@lru_cache(maxsize=64)
def shadow_image(kind: str, variant: int = 0) -> np.ndarray:
    """The prop's silhouette, blurred and dark, to draw under it with a fixed offset."""
    alpha = prop_image(kind, variant)[..., 3].astype(np.float32) / 255
    soft = ndimage.gaussian_filter(alpha, SIZE * 0.02)
    out = np.zeros((SIZE, SIZE, 4), np.uint8)
    out[..., 3] = np.clip(soft * 130, 0, 255)
    return out


def image_scale(radius: float) -> float:
    """World metres per image pixel for an obstacle of this radius."""
    return 2 * radius * ROOM / SIZE


def shadow_offset(radius: float) -> tuple[float, float]:
    """Metres a prop's shadow falls from it: down and to the right, the light top left."""
    d = 0.03 + 0.18 * radius
    return d, -d


def walking_frame(t: float, speed: float, radius: float) -> str:
    """Which of the two walking pictures to show: steps of about a body width."""
    stride = max(radius, 0.05) * 1.4
    return "person" if math.floor(t * speed / stride) % 2 == 0 else "person_b"
