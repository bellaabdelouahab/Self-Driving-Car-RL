"""The small pictures of the tracks in the Track panel."""

import numpy as np

from sdc.app.track_picker import TrackPicker
from sdc.simulator.random_tracks import TrackPool


def picker(count):
    tracks, picked = TrackPool(1, seed=0).tracks * count, []
    p = TrackPicker(tracks, picked.append)
    p.place(0, 0, *p.measure(1.0), 1.0)
    return p, tracks, picked


def test_a_click_picks_that_track():
    p, _, picked = picker(8)
    p.pictures[7].press(0, 0)
    blank = p.rows.items[-1].children()[-1]
    blank.press(0, 0)  # nothing there
    assert picked == [7]


def test_it_scrolls_to_the_picked_track_once():
    p, _, _ = picker(20)
    p.show(19)
    assert p.pictures[19].active and p.scroll > 0
    p.scroll_by(-p.scroll)
    p.show(19)  # looking around isn't undone
    assert p.scroll == 0


def test_a_new_track_joins_the_list():
    p, tracks, _ = picker(3)
    assert not p.fill()
    tracks.append(tracks[0])
    assert p.fill() and len(p.pictures) == 4 and len(p.rows.items) == 2


def test_the_whole_track_fits_in_its_picture():
    p, _, _ = picker(1)
    picture = p.pictures[0]
    walls = np.abs(np.vstack(picture.fitted()))
    assert walls[:, 0].max() <= picture.rect.w / 2 and walls[:, 1].max() <= picture.rect.h / 2
