"""How the track looks: a few themes, each baked into one RGBA image per track.

Everything is drawn with numpy from the track's geometry, so there are no image files to
ship. The road edge comes from the track's own distance field, so the asphalt ends exactly
where the physics puts the wall; kerbs, run-off and pavement are drawn outside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from sdc.simulator import geometry as geo
from sdc.simulator.geometry import Array
from sdc.simulator.track import Track

PIXEL = 0.025  # metres per pixel of the baked image
MARGIN = 6.0  # metres of surroundings baked around the track
FADE = 2.0  # metres over which the surroundings fade into the plain background
MAX_SIDE = 8192  # pixels; many graphics cards take no bigger picture
MAX_PIXELS = 9_000_000  # big drawn tracks get coarser pixels instead of a huge image
KERB_RADIUS = 3.0  # kerbs where the bend's radius is below this many track widths
KERB_MIN = 0.8  # metres: shorter kerb runs are dropped
KERB_BLOCK, KERB_WIDTH = 0.22, 0.16  # metres, of one red or white block
LINE = (0.035, 0.085)  # metres from the road's edge to the painted line's two sides
DASH = (0.8, 0.022)  # metres from one centre dash to the next, and half its width
KERB_PAD = 0.4  # metres a kerb runs on before and after the tight part

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Theme:
    name: str
    surround: RGB  # grass, earth or pavement around the road
    surround_grain: float  # how much the surroundings' colour varies, 0..1
    stripes: float  # mowing stripe contrast; 0 = none
    road: RGB
    road_grain: float
    edge_line: RGB | None  # painted just inside the road edge
    kerbs: tuple[RGB, RGB] | None  # alternating blocks on tight bends
    band: RGB | None  # a pavement or gravel band all along the outside of the road
    band_width: float  # metres
    centre_dash: RGB | None
    checker: bool  # a chequered start/finish line
    patch: str  # what low-grip patches look like: dust, puddle, mud or oil
    gravel: float  # 0..1: stones in the road (a little reads as asphalt aggregate)
    ruts: float  # 0..1: darker wheel tracks
    glow: float  # 0..1: lit edge lines and floodlights (night)
    props: tuple[str, ...]  # obstacle props, small to large (see app/props.py)
    slabs: float = 0.0  # metres: paving slabs in the surroundings; 0 = none

    @property
    def background(self) -> RGB:
        return self.surround


CIRCUIT = Theme(
    name="circuit",
    surround=(70, 118, 52),
    surround_grain=0.10,
    stripes=0.035,
    road=(84, 86, 90),
    road_grain=0.08,
    edge_line=(238, 238, 234),
    kerbs=((206, 38, 36), (240, 240, 236)),
    band=None,
    band_width=0.0,
    centre_dash=None,
    checker=True,
    patch="dust",
    gravel=0.3,
    ruts=0.0,
    glow=0.0,
    props=("cone", "tyre", "barrel", "tyres", "bales"),
)

STREET = Theme(
    name="street",
    surround=(74, 76, 78),
    surround_grain=0.06,
    stripes=0.0,
    road=(56, 58, 62),
    road_grain=0.07,
    edge_line=None,
    kerbs=None,
    band=(150, 148, 142),
    band_width=0.32,
    centre_dash=(232, 228, 214),
    slabs=1.5,
    checker=False,
    patch="puddle",
    gravel=0.3,
    ruts=0.0,
    glow=0.0,
    props=("cone", "barrel", "tyre", "barrels", "car"),
)

RALLY = Theme(
    name="rally",
    surround=(104, 92, 62),
    surround_grain=0.16,
    stripes=0.0,
    road=(158, 132, 98),
    road_grain=0.12,
    edge_line=None,
    kerbs=None,
    band=(128, 108, 80),
    band_width=0.18,
    centre_dash=None,
    checker=False,
    patch="mud",
    gravel=1.0,
    ruts=1.0,
    glow=0.0,
    props=("cone", "tyre", "tyres", "bales", "car"),
)

NIGHT = replace(
    CIRCUIT,
    name="night",
    surround=(18, 34, 22),
    road=(34, 36, 42),
    kerbs=((120, 26, 28), (150, 150, 152)),
    edge_line=(255, 250, 225),
    patch="oil",
    glow=1.0,
)

BY_NAME: dict[str, Theme] = {t.name: t for t in (CIRCUIT, STREET, RALLY, NIGHT)}
THEMES = tuple(BY_NAME)  # names, in menu order
DEFAULT = "circuit"


def get_theme(name: str) -> Theme:
    try:
        return BY_NAME[name.lower()]
    except KeyError:
        raise ValueError(f"unknown theme '{name}', pick one of {', '.join(THEMES)}") from None


@dataclass
class Baked:
    """A track drawn into an image. Row 0 is the bottom (smallest y), as OpenGL wants it."""

    rgba: np.ndarray  # (rows, cols, 4) uint8
    origin: Array  # world position of the image's bottom-left corner
    pixel: float  # metres per pixel


# --- noise ----------------------------------------------------------------------


@lru_cache(maxsize=16)
def noise_tile(size: int, scale: float, seed: int) -> np.ndarray:
    """A square of smooth noise that tiles seamlessly, roughly -1..1. `scale` is the feature
    size in pixels. Filtering white noise in the Fourier domain makes it periodic for free."""
    rng = np.random.default_rng(seed)
    white = np.fft.rfft2(rng.standard_normal((size, size)))
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    gauss = np.exp(-((fx**2 + fy**2) * (math.pi * scale) ** 2))
    smooth = np.fft.irfft2(white * gauss, (size, size))
    return (smooth / (3 * smooth.std())).clip(-1, 1).astype(np.float32)


def tiled(shape: tuple[int, int], size: int, scale: float, seed: int) -> np.ndarray:
    tile = noise_tile(size, scale, seed)
    reps = (-(-shape[0] // size), -(-shape[1] // size))
    return np.tile(tile, reps)[: shape[0], : shape[1]]


def grain(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Fine grain plus slow blotches; tiles of different sizes so the repeat doesn't show."""
    fine = tiled(shape, 256, 0.6, seed)
    mid = tiled(shape, 384, 6.0, seed + 1)
    slow = tiled(shape, 512, 40.0, seed + 2)
    return 0.45 * fine + 0.3 * mid + 0.45 * slow


# --- geometry per pixel ---------------------------------------------------------


def kerb_runs(track: Track, spacing: float = 0.05) -> tuple[Array, Array, Array, Array]:
    """The centre line resampled every `spacing` metres: points, arc length, width and a bool
    per point saying whether its bend is tight enough for kerbs."""
    closed = track.closed
    pts = geo.resample(track.centerline, spacing, closed)
    s = geo.cumulative_length(pts, closed)[: len(pts)]
    width = np.interp(s, track._s[: len(track.width)], track.width)
    # curvature on the original points, smoothed over about a metre so kinks don't flicker
    k = np.abs(geo.curvature(track.centerline, closed))
    step = max(track.length / len(track.centerline), 1e-6)
    k = ndimage.uniform_filter1d(k, max(1, round(1.0 / step)), mode="wrap" if closed else "nearest")
    k = np.interp(s, track._s[: len(k)], k)
    tight = k * width * KERB_RADIUS > 1
    n = len(tight)
    if closed:  # work on three laps end to end so runs over the seam behave
        tight = np.tile(tight, 3)
    pad = round(KERB_PAD / spacing)
    tight = ndimage.binary_dilation(tight, np.ones(2 * pad + 1, bool))
    labels, count = ndimage.label(tight)
    sizes = ndimage.sum(tight, labels, np.arange(1, count + 1)) * spacing
    tight &= np.concatenate([[False], sizes >= KERB_MIN])[labels]
    if closed:
        tight = tight[n : 2 * n]
    return pts, s, width, tight


def _cover(d: np.ndarray, edge: float, px: float) -> np.ndarray:
    """0..1 coverage of `d > edge`, blended over one pixel so edges don't stair-step."""
    return np.clip((d - edge) / px + 0.5, 0, 1)


def _mix(base: np.ndarray, colour: object, alpha: np.ndarray) -> None:
    c = np.asarray(colour, dtype=np.float32)
    a = alpha[..., None] if alpha.ndim < base.ndim else alpha
    base += (c - base) * a


# --- baking ---------------------------------------------------------------------


def bake(
    track: Track,
    theme: Theme | str = DEFAULT,
    patches: Array | None = None,
    max_pixels: int = MAX_PIXELS,
) -> Baked:
    """The track, its surroundings and its low-grip patches as one image."""
    t = get_theme(theme) if isinstance(theme, str) else theme
    walls = np.vstack([track.left_wall, track.right_wall])
    lo = walls.min(axis=0) - MARGIN
    hi = walls.max(axis=0) + MARGIN
    px = max(
        PIXEL,
        math.sqrt(float(np.prod(hi - lo)) / max_pixels),
        float(np.max(hi - lo)) / (MAX_SIDE - 1),
    )
    cols, rows = (int(v) for v in np.ceil((hi - lo) / px))
    shape = (rows, cols)
    ys = lo[1] + (np.arange(rows, dtype=np.float32) + 0.5) * px
    xs = lo[0] + (np.arange(cols, dtype=np.float32) + 0.5) * px

    # rough distance to the wall, positive on the road: the physics' field, nearest cell
    sdf_rows, sdf_cols = track.sdf.shape
    gr = np.clip(((ys - track.origin[1]) / track.resolution).astype(int), 0, sdf_rows - 1)
    gc = np.clip(((xs - track.origin[0]) / track.resolution).astype(int), 0, sdf_cols - 1)
    d = track.sdf.astype(np.float32)[np.ix_(gr, gc)]

    seed = 7
    img: np.ndarray = np.empty((*shape, 3), np.float32)
    img[:] = t.surround
    g = grain(shape, seed)
    img *= (1 + t.surround_grain * g)[..., None]
    if t.stripes:
        # mowing stripes, diagonal, soft-edged
        u = (xs[None, :] * 0.8 + ys[:, None] * 0.6) / 2.4
        img *= (1 + t.stripes * np.clip(4 * np.sin(math.pi * u), -1, 1))[..., None]
    if t.slabs:
        jx = np.abs((xs / t.slabs) % 1 - 0.5) > 0.5 - px / t.slabs
        jy = np.abs((ys / t.slabs) % 1 - 0.5) > 0.5 - px / t.slabs
        img *= np.where(jy[:, None] | jx[None, :], 0.86, 1.0)[..., None]
        # each slab a slightly different shade
        sx, sy = np.floor(xs / t.slabs).astype(int), np.floor(ys / t.slabs).astype(int)
        shade = np.sin(sy[:, None] * 12.9898 + sx[None, :] * 78.233) * 43758.5453 % 1
        img *= (0.96 + 0.06 * shade)[..., None]

    # only pixels near the road need to know where along the track they are
    reach = t.band_width + 0.25
    near = d > -reach - 0.1
    ri, ci = np.nonzero(near)
    p = np.column_stack([xs[ci], ys[ri]]).astype(np.float64)
    line, s_line, w_line, tight = kerb_runs(track)
    _, idx = cKDTree(line).query(p, workers=-1)
    tangent = geo.tangents(line, track.closed)[idx]
    rel = p - line[idx]
    s = (s_line[idx] + np.einsum("ij,ij->i", rel, tangent)).astype(np.float32)
    lat = (tangent[:, 0] * rel[:, 1] - tangent[:, 1] * rel[:, 0]).astype(np.float32)
    # the wall's distance from the centre line rather than the grid's distance field: the
    # grid is 5 cm cells and a thin painted line would show every step
    dn = (w_line[idx] / 2 - np.abs(lat)).astype(np.float32)
    view = img[near]  # copy; written back below
    gn = g[near]

    road_alpha = _cover(dn, 0.0, px)
    out = 1 - road_alpha

    if t.band is not None:
        band = np.asarray(t.band, np.float32) * (1 + 0.5 * t.surround_grain * gn[:, None])
        if t.name == "street":  # slab joints
            joint = np.abs(((s / 0.5) % 1) - 0.5) > 0.47
            band = band * np.where(joint, 0.85, 1.0)[:, None]
            kerb_stone = _cover(-dn, 0.0, px) * _cover(dn, -0.05, px)
            band = band + (np.array([30, 30, 30], np.float32) * kerb_stone[:, None])
        _mix(view, band, _cover(dn, -t.band_width, px) * out)

    if t.kerbs is not None:
        red, white = (np.asarray(c, np.float32) for c in t.kerbs)
        phase = (s / KERB_BLOCK) % 2
        # coverage of the red half of each pair, soft at both block edges
        r = np.where(
            phase < 1, np.clip(np.minimum(phase, 1 - phase) * KERB_BLOCK / px + 0.5, 0, 1), 0
        )
        colour = white + (red - white) * r[:, None]
        width = KERB_WIDTH
        colour *= (0.82 + 0.18 * np.clip(1 + dn / width, 0, 1))[:, None]  # rounded, darker out
        kerb = _cover(dn, -width, px) * out * tight[idx]
        _mix(view, colour, kerb)

    road = np.asarray(t.road, np.float32) * (1 + t.road_grain * gn[:, None])
    if t.gravel:
        speck = tiled(shape, 256, 0.35, seed + 5)[near]
        stones = np.clip(np.abs(speck) - 0.45, 0, 1) * np.sign(speck)  # light and dark bits
        road *= (1 + 0.35 * t.gravel * stones)[:, None]
    if t.ruts:
        for side in (-0.32, 0.32):
            rut = np.exp(-(((lat - side) / 0.16) ** 2))
            road *= (1 - 0.07 * t.ruts * rut)[:, None]
    _mix(view, road, road_alpha)

    if t.edge_line is not None:
        line_mask = _cover(dn, LINE[0], px) * _cover(-dn, -LINE[1], px)
        if t.glow:
            halo = np.exp(-(((dn - 0.06) / 0.09) ** 2)) * 0.35 * t.glow
            view += np.asarray(t.edge_line, np.float32) * halo[:, None] * 0.5
        _mix(view, t.edge_line, line_mask)

    if t.centre_dash is not None:
        dash = _cover(-np.abs(lat), -DASH[1], px) * (((s / DASH[0]) % 1) < 0.5) * road_alpha
        _mix(view, np.asarray(t.centre_dash, np.float32) * (0.9 + 0.1 * gn[:, None]), dash * 0.9)

    if t.checker:
        s0 = float(track._s[track.spec.start_index])
        ds = s - s0
        if track.closed:
            ds = (ds + track.length / 2) % track.length - track.length / 2
        q = 0.1
        cell = (np.floor(ds / q) + np.floor(lat / q)) % 2
        on = (np.abs(ds) < q) & (dn > 0.1)
        chk = np.where(cell == 0, 20.0, 240.0).astype(np.float32)
        _mix(view, np.repeat(chk[:, None], 3, axis=1) * (0.6 if t.glow else 1.0), on * road_alpha)

    img[near] = view
    d[near] = dn  # the smooth distance, for the patches' edges

    if patches is not None and len(patches):
        _patches(img, d, lo, px, patches, t, seed)

    if t.glow:
        _floodlights(img, track, lo, px, t.glow)

    # fade the surroundings into the plain background at the image's edge
    ramp_y = np.clip(np.minimum(ys - lo[1], hi[1] - ys) / FADE, 0, 1).astype(np.float32)
    ramp_x = np.clip(np.minimum(xs - lo[0], hi[0] - xs) / FADE, 0, 1).astype(np.float32)
    fade = np.minimum.outer(ramp_y, ramp_x)[..., None]
    bg = np.asarray(t.background, np.float32)
    img = bg + (img - bg) * fade

    rgba = np.empty((*shape, 4), np.uint8)
    rgba[..., :3] = np.clip(img, 0, 255)
    rgba[..., 3] = 255
    return Baked(rgba, lo, px)


def _patches(
    img: np.ndarray, d: np.ndarray, lo: Array, px: float, found: Array, t: Theme, seed: int
) -> None:
    """Low-grip patches painted where the physics has them, stronger the less grip."""
    rows, cols = d.shape
    for k, (x, y, r, grip) in enumerate(found):
        strength = float(np.clip((1 - grip) / 0.5, 0.25, 1))
        c0, c1 = max(0, int((x - r - lo[0]) / px)), min(cols, int((x + r - lo[0]) / px) + 2)
        r0, r1 = max(0, int((y - r - lo[1]) / px)), min(rows, int((y + r - lo[1]) / px) + 2)
        if c0 >= c1 or r0 >= r1:
            continue
        yy = lo[1] + (np.arange(r0, r1) + 0.5) * px
        xx = lo[0] + (np.arange(c0, c1) + 0.5) * px
        dist = np.hypot(xx[None, :] - x, yy[:, None] - y) / r  # 0 centre, 1 edge
        n = tiled((r1 - r0, c1 - c0), 128, 7.0, seed + 11 + k)
        on_road = _cover(d[r0:r1, c0:c1], -0.15 if t.patch == "dust" else 0.0, px)
        view = img[r0:r1, c0:c1]
        if t.patch == "dust":
            a = np.clip(1 - dist, 0, 1) ** 0.8 * (0.75 + 0.5 * n) * 0.85 * strength
            colour = np.array([186, 160, 118], np.float32) * (1 + 0.08 * n[..., None])
        elif t.patch == "mud":
            a = np.clip((1 - dist + 0.25 * n) * 4, 0, 1) * 0.8 * strength
            colour = np.array([96, 74, 52], np.float32) * (1 + 0.15 * n[..., None])
        else:  # puddle or oil: a crisp, wobbly edge and a sheen
            a = np.clip((1 - dist + 0.2 * n) * 6, 0, 1) * (0.45 + 0.3 * strength)
            if t.patch == "oil":
                hue = np.stack([np.sin(6 * dist + 3 * n + k) for k in (0, 2.1, 4.2)], axis=-1)
                colour = np.array([14, 14, 18], np.float32) + 10 * hue * (dist[..., None] > 0.5)
            else:
                colour = np.array([44, 52, 64], np.float32) * (1 + 0.25 * n[..., None])
            sheen = np.exp(-(((dist - 0.55) / 0.12) ** 2)) * np.clip(n + 0.2, 0, 1)
            colour = colour + 55 * sheen[..., None]
        _mix(view, colour, a * on_road)


def _floodlights(img: np.ndarray, track: Track, lo: Array, px: float, strength: float) -> None:
    """Pools of warm light along the track, every few metres, on alternating sides."""
    rows, cols = img.shape[:2]
    reach = 3.0  # metres a pool lights
    tint = np.array([1.0, 0.95, 0.82], np.float32)
    for k, s in enumerate(np.arange(0.0, track.length, 7.0)):
        pose = track.pose_at(float(s))
        half = float(np.interp(s, track._s[: len(track.width)], track.width)) / 2
        side = (half + 0.5) * (1 if k % 2 else -1)
        x = pose.x - math.sin(pose.yaw) * side
        y = pose.y + math.cos(pose.yaw) * side
        c0, c1 = max(0, int((x - reach - lo[0]) / px)), min(cols, int((x + reach - lo[0]) / px))
        r0, r1 = max(0, int((y - reach - lo[1]) / px)), min(rows, int((y + reach - lo[1]) / px))
        if c0 >= c1 or r0 >= r1:
            continue
        yy = lo[1] + (np.arange(r0, r1) + 0.5) * px
        xx = lo[0] + (np.arange(c0, c1) + 0.5) * px
        dist = np.hypot(xx[None, :] - x, yy[:, None] - y)
        gain = 1 + 1.4 * strength * np.exp(-((dist / 1.8) ** 2))
        img[r0:r1, c0:c1] *= 1 + (gain[..., None] - 1) * tint
        img[r0:r1, c0:c1] += (np.clip(0.12 - dist, 0, 0.12) / 0.12 * 200)[..., None]  # lamp
