"""The small pictures of the tracks in the Track panel."""

import numpy as np

from sdc.app.track_picker import TrackPicker
from sdc.simulator.random_tracks import TrackPool


def picker(count):
    track, picked = TrackPool(1, seed=0).tracks[0], []
    p = TrackPicker([track] * count, picked.append)
    p.place(0, 0, *p.measure(1.0), 1.0)
    return p, picked


def test_a_click_picks_that_track():
    p, picked = picker(8)
    p.show(0)
    p.turn(1)
    p.pictures[1].press(0, 0)
    p.pictures[4].press(0, 0)  # nothing there
    assert picked == [7]


def test_it_turns_to_the_page_of_a_new_track_and_then_stays_put():
    p, _ = picker(8)
    p.show(7)
    assert p.page == 1 and [x.active for x in p.pictures] == [False, True] + [False] * 4
    p.turn(1)
    p.show(7)
    assert p.page == 0 and not any(x.active for x in p.pictures)


def test_the_whole_track_fits_in_its_picture():
    p, _ = picker(1)
    p.show(0)
    picture = p.pictures[0]
    walls = np.abs(np.vstack(picture.fitted()))
    assert walls[:, 0].max() <= picture.rect.w / 2 and walls[:, 1].max() <= picture.rect.h / 2
