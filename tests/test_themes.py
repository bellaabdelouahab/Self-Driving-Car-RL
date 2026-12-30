"""Track themes and obstacle props: pure numpy, no window needed."""

import math
import time

import numpy as np
import pytest

from sdc.__main__ import THEME_NAMES, build_parser
from sdc.app import props
from sdc.app.themes import THEMES, bake, get_theme, kerb_runs
from sdc.app.track_lines import Lines
from sdc.simulator.track import Track, TrackSpec


def stadium(straight=12.0, radius=4.0, width=2.0, spacing=0.25) -> Track:
    """Two straights joined by half circles, anticlockwise from the bottom straight."""
    pts = []
    for x in np.arange(0, straight, spacing):
        pts.append((x, -radius))
    for a in np.arange(-math.pi / 2, math.pi / 2, spacing / radius):
        pts.append((straight + radius * math.cos(a), radius * math.sin(a)))
    for x in np.arange(straight, 0, -spacing):
        pts.append((x, radius))
    for a in np.arange(math.pi / 2, 3 * math.pi / 2, spacing / radius):
        pts.append((radius * math.cos(a), radius * math.sin(a)))
    return Track(TrackSpec(id="stadium", centerline=pts, width=[width] * len(pts)))


def test_kerbs_go_on_the_bends_not_the_straights():
    track = stadium()
    pts, _, width, tight = kerb_runs(track)
    assert np.allclose(width, 2.0)
    bend = pts[:, 0] > 12.5  # well into the right-hand bend
    middle = (np.abs(pts[:, 0] - 6) < 3) & (np.abs(pts[:, 1]) > 3)  # middle of the straights
    assert tight[bend].all()
    assert not tight[middle].any()
    # they run on a little past the bend
    entry = (pts[:, 0] > 11.9) & (pts[:, 0] < 12.0)
    assert tight[entry].all()


def test_gentle_track_gets_no_kerbs():
    assert not kerb_runs(stadium(radius=10.0))[3].any()


@pytest.mark.parametrize("name", THEMES)
def test_bake_paints_the_road_where_the_physics_has_it(name):
    track = stadium()
    baked = bake(track, name)
    rows, cols = baked.rgba.shape[:2]
    rng = np.random.default_rng(0)
    p = baked.origin + rng.uniform(0, 1, (4000, 2)) * [cols, rows] * baked.pixel
    d = track.distance(p)
    cell = ((p - baked.origin) / baked.pixel).astype(int)
    rgb = baked.rgba[cell[:, 1], cell[:, 0], :3].astype(float)
    theme = get_theme(name)
    # the bare road colour, away from lines, kerbs and the start line
    road = (d > 0.3) & (np.abs(p[:, 0] - track.centerline[0, 0]) > 1)
    off = d < -1.0
    to_road = np.abs(rgb - theme.road).sum(axis=1)
    to_surround = np.abs(rgb - theme.surround).sum(axis=1)
    assert np.median(to_road[road]) < np.median(to_surround[road])
    assert np.median(to_surround[off]) < np.median(to_road[off])
    assert (baked.rgba[..., 3] == 255).all()


@pytest.mark.parametrize("name", THEMES)
def test_nothing_stands_on_the_road(name):
    track = stadium()
    bare, full = (bake(track, name, scenery=on) for on in (False, True))
    changed = (bare.rgba != full.rgba).any(axis=2)
    rows, cols = np.nonzero(changed)
    assert changed.mean() > 0.05  # something stands around it
    places = full.origin + (np.column_stack([cols, rows]) + 0.5) * full.pixel
    assert track.distance(places).max() < 0


def test_circuit_has_a_chequered_start_line():
    track = stadium()
    baked = bake(track, "circuit")
    x0, y0 = track.centerline[0]
    ys = np.linspace(y0 - 0.6, y0 + 0.6, 40)
    cells = ((np.column_stack([np.full_like(ys, x0), ys]) - baked.origin) / baked.pixel).astype(int)
    grey = baked.rgba[cells[:, 1], cells[:, 0], :3].mean(axis=1)
    assert grey.min() < 50 and grey.max() > 200


def test_bake_is_quick_enough():
    track = stadium(straight=30.0, radius=8.0)
    bake(track, "circuit")  # warm the noise cache
    start = time.perf_counter()
    bake(track, "circuit", np.array([[5.0, -8.0, 0.8, 0.6]]))
    assert time.perf_counter() - start < 3.0  # about 0.5 s on a laptop; slack for CI


def test_theme_names():
    assert THEMES[0] == "circuit"
    assert get_theme("Night").name == "night"
    with pytest.raises(ValueError, match="unknown theme"):
        get_theme("lava")
    assert THEME_NAMES == THEMES  # the CLI keeps its own copy to stay light
    assert build_parser().parse_args(["view", "--theme", "rally"]).theme == "rally"


@pytest.mark.parametrize("kind", [*props.KINDS, "person", "person_b"])
def test_props_fit_their_collision_disc(kind):
    img = props.prop_image(kind, 1)
    assert img.shape == (props.SIZE, props.SIZE, 4)
    c = (np.arange(props.SIZE) + 0.5) / props.SIZE * 2 - 1
    r = np.hypot(*np.meshgrid(c, c)) * props.ROOM  # in disc radii
    solid = img[..., 3] > 200
    assert solid.sum() > 0.1 * props.SIZE**2
    assert r[solid].max() < 1.05  # only the soft shadow reaches past the disc


def test_prop_choice_is_deterministic_and_by_size():
    kinds = ("cone", "tyres", "barrel", "hay")
    assert props.pick(0, 0.15, 0.15, 0.35, kinds) == "cone"
    assert props.pick(0, 0.35, 0.15, 0.35, kinds) == "hay"
    picks = [props.pick(i, 0.25, 0.15, 0.35, kinds) for i in range(9)]
    assert picks == [props.pick(i, 0.25, 0.15, 0.35, kinds) for i in range(9)]
    assert len(set(picks)) > 1
    for name in THEMES:
        assert set(get_theme(name).props) <= set(props.KINDS)


def test_the_painted_lines_lie_where_the_physics_has_the_wall():
    track = stadium()
    points, colors, triangles = Lines(track, get_theme("circuit")).triangles()
    assert triangles.max() < len(points) == len(colors)
    d = track.distance(points)
    white = (colors[:, :3] == get_theme("circuit").edge_line).all(axis=1)
    assert white.any()
    assert np.abs(d[white] - 0.06).max() < 0.06  # just inside the wall, all the way round
    assert d.min() > -0.25  # kerbs reach no further than that outside
    assert len(Lines(track, get_theme("rally")).triangles()[0]) == 0  # nobody paints dirt
