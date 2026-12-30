import numpy as np
import pytest

from sdc.app.keyboard import Keys, keyboard_controls
from sdc.simulator.car import Car
from sdc.simulator.env import BatchedEnv
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track, TrackSpec


def test_key_mapping():
    assert keyboard_controls(Keys()).tolist() == [0, 0, 0]
    assert keyboard_controls(Keys(left=True, up=True)).tolist() == [1, 1, 0]
    assert keyboard_controls(Keys(right=True, down=True, handbrake=True)).tolist() == [-1, -1, 1]
    assert keyboard_controls(Keys(left=True, right=True)).tolist() == [0, 0, 0]


def test_driving_with_keys_moves_and_turns_the_car():
    pts = [(10 * np.cos(t), 10 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 252, endpoint=False)]
    ring = Track(TrackSpec(id="ring", centerline=pts, width=[3.0] * len(pts)))
    env = BatchedEnv(
        Car.builtin(), ring, EnvSettings(cars=1, random_start=False, both_directions=False)
    )
    env.reset()
    yaw = env.state.yaw[0]
    for _ in range(10):
        env.step(keyboard_controls(Keys(up=True, left=True))[None])
    assert env.state.vx[0] > 1.0
    assert np.sin(env.state.yaw[0] - yaw) > 0  # turned left


def test_steering_turns_gradually_and_centres():
    from sdc.app.keyboard import Steering

    s = Steering(sensitivity=0.5, speed=2.0, build_up=0.01)
    left = Keys(left=True)
    assert s.controls(left, 0.1)[0] == pytest.approx(
        0.1
    )  # a fifth of the way: 2 a second for 0.1 s
    for _ in range(10):
        s.controls(left, 0.1)
    assert s.angle == pytest.approx(0.5)  # capped by the sensitivity
    s.controls(Keys(), 0.1)
    assert s.angle == pytest.approx(0.3)  # back towards centre twice as fast


def test_a_held_key_presses_the_gas_gradually_and_a_tap_holds_it_part_way():
    from sdc.app.keyboard import Steering

    s = Steering(pedal_speed=2.5)
    assert s.controls(Keys(up=1), 0.1)[1] == pytest.approx(0.25)
    for _ in range(10):
        s.controls(Keys(up=1), 0.1)
    assert s.pedal == 1.0
    for _ in range(40):  # down two thirds of the time: it hovers where pressing and easing meet
        s.controls(Keys(up=2 / 3), 0.05)
    assert 0 < s.pedal < 1
    assert s.controls(Keys(down=1), 0.1)[1] < 0  # the brake bites at once


def test_a_tap_between_two_steps_counts():
    from sdc.app.keyboard import Presses

    presses = Presses()
    presses.add(Keys(left=1), 0.01)
    presses.add(Keys(), 0.03)
    assert presses.take(Keys()).left == pytest.approx(0.25)
    assert presses.take(Keys(right=1)).right == 1  # nobody looked in between


def test_the_arrows_steer_less_at_speed_and_more_into_a_slide():
    from sdc.app.keyboard import gas_room, steering_room

    p = Car.builtin("drift").params()
    slow, fast = steering_room(1.0, 0.0, p), steering_room(5.0, 0.0, p)
    assert slow[0] > fast[0] == fast[1]
    left, right = steering_room(4.0, 2.0, p)  # sliding to its left
    assert left > right
    assert gas_room(4.0, 2.0, p) < gas_room(4.0, 0.0, p)  # so that a held key can't spin it


def test_an_easy_car_steers_gently_but_still_catches_a_slide():
    from sdc.app.keyboard import gentle, steering_room

    p = Car.builtin("drifter").params()
    room = steering_room(3.0, 0.0, p)
    easy = gentle(room, 3.0, 0.0, p)
    assert easy[0] == easy[1] < 0.8 * room[0]
    left, right = gentle(steering_room(3.0, 1.0, p), 3.0, 1.0, p)  # sliding to its left
    assert left > right == pytest.approx(easy[1], rel=0.1)


def test_a_tap_is_a_nudge_and_the_other_arrow_brings_the_wheel_back():
    from sdc.app.keyboard import Steering

    tap, held = Steering(), Steering()
    tap.controls(Keys(left=1), 0.05)
    for _ in range(10):
        held.controls(Keys(left=1), 0.05)
    assert 0 < tap.angle < 0.05 and held.angle > 0.8
    for _ in range(4):
        held.controls(Keys(right=1), 0.05)
    assert held.angle <= 0
