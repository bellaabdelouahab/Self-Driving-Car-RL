"""Driving a car with the keyboard: arrows steer and drive, Space is the handbrake.

Keys are on or off, so `Steering` turns them into a wheel and two pedals: the longer a key is
held, the further it goes, and letting go eases it back. A tap is a small nudge. How far
the arrows steer and the gas goes depends on what the tyres can use (`steering_room`,
`gas_room`), and `sensitivity` scales the steering.
`keyboard_controls` is the raw version: everything at full while a key is down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from sdc.simulator.car import CarParams
from sdc.simulator.physics import GRAVITY

REAR_SHARE = 0.65  # of the car's weight, on the rear tyres when it speeds up
LIGHT_SLIDE, DEEP_SLIDE = math.radians(12), math.radians(40)
TYRE_BITE = math.radians(8)  # past this angle to the road, a front tyre turns the car no better
TIGHTEST_TURN = 1.5  # metres; the tightest corners are near 3
FASTEST_TURN = 1.8  # rad/s


@dataclass
class Keys:
    """Which keys are down: 0 or 1, or the share of the time since last asked."""

    left: float = 0.0
    right: float = 0.0
    up: float = 0.0
    down: float = 0.0
    handbrake: float = 0.0


class Presses:
    """How long each key was down between two steps, so that a quick tap counts too."""

    def __init__(self) -> None:
        self.held = Keys()
        self.time = 0.0

    def add(self, keys: Keys, dt: float) -> None:
        for f in fields(Keys):
            setattr(self.held, f.name, getattr(self.held, f.name) + dt * getattr(keys, f.name))
        self.time += dt

    def take(self, now: Keys) -> Keys:
        """The share of the time each key was down since the last call, or `now` if nobody
        looked in between."""
        held, time = self.held, self.time
        self.held, self.time = Keys(), 0.0
        if time <= 0:
            return now
        return Keys(*(getattr(held, f.name) / time for f in fields(Keys)))


@dataclass
class Steering:
    sensitivity: float = 1.0  # how far the arrows steer, as a share of what the speed allows
    speed: float = 3.0  # how fast: 3 = all the way in a third of a second
    pedal_speed: float = 2.5  # how fast a held key presses the gas; the brake is twice as fast
    build_up: float = 0.4  # seconds a key is held before the wheel turns at that speed
    top_speed: float = 11 / 3.6  # m/s where the gas stops pushing
    good_car: bool = True  # good tyres and no faults, instead of the car the AI gets
    turning: float = 0.0  # seconds the arrow has been held; negative: the right one
    angle: float = 0.0  # where the wheel is now, -1..1, positive left
    pedal: float = 0.0  # gas 0..1, brake below zero

    def controls(
        self, keys: Keys, dt: float, room: tuple[float, float] = (1.0, 1.0), gas: float = 1.0
    ) -> np.ndarray:
        """(steer, throttle, handbrake). `room` is how far the wheel may go left and right, and
        `gas` how far the gas may go down."""
        side, push = keys.left - keys.right, keys.up - keys.down
        reach = min(room[0 if side > 0 else 1] * self.sensitivity, 1.0)
        # a key that was down for part of the time turns the wheel for that part only
        held = abs(side) * dt
        centring = self.speed * 2 * max(abs(self.angle), 0.2)  # quicker, like a real car
        if side * self.angle < 0:  # the other way: back to the middle first, and at once
            self.angle = _towards(self.angle, 0.0, self.speed * 3 * held)
        else:
            # slowly at first, so that a tap only nudges the car
            self.turning = self.turning + side * dt if side * self.turning > 0 else side * dt
            pace = min(0.15 + abs(self.turning) / self.build_up, 1.0)
            target = math.copysign(reach, side)
            self.angle = _towards(self.angle, target, self.speed * reach * pace * held)
        if not side:
            self.turning = 0.0
        self.angle = _towards(self.angle, 0.0, centring * (dt - held))

        held = abs(push) * dt
        target, rate = (gas, self.pedal_speed) if push > 0 else (-1.0, self.pedal_speed * 2)
        if target * self.pedal < 0:  # changing pedals: the first one comes up at once
            self.pedal = 0.0
        self.pedal = _towards(self.pedal, target, rate * held)
        self.pedal = _towards(self.pedal, 0.0, self.pedal_speed * 2 * (dt - held))
        return np.array([self.angle, self.pedal, keys.handbrake])


def _towards(value: float, target: float, step: float) -> float:
    return value + min(max(target - value, -step), step)


def steering_room(vx: float, vy: float, p: CarParams) -> tuple[float, float]:
    """How far the wheels are worth turning left and right, as shares of full lock: up to where
    the front tyres slip at this speed, and as far as the car slides when steering into it."""
    speed = max(math.hypot(vx, vy), 1.0)
    grip = math.atan(p.wheelbase * p.mu * GRAVITY / speed**2) + TYRE_BITE
    slide = math.atan2(vy, vx) if vx > 1.0 else 0.0  # positive: the car moves to its left
    left, right = grip + max(slide, 0.0), grip + max(-slide, 0.0)
    return min(left / p.max_steer, 1.0), min(right / p.max_steer, 1.0)


def gentle(room: tuple[float, float], vx: float, vy: float, p: CarParams) -> tuple[float, float]:
    """`room` cut down to the corners a track really has. Steering into a slide stays free."""
    bend = min(1 / TIGHTEST_TURN, FASTEST_TURN / max(math.hypot(vx, vy), 1.0))
    enough = math.atan(p.wheelbase * bend) / p.max_steer
    slide = max(room) - min(room)
    left, right = (min(r, enough + (slide if r > min(room) else 0.0)) for r in room)
    return left, right


def gas_room(vx: float, vy: float, p: CarParams) -> float:
    """How far down the gas is worth pressing: enough to spin the rear wheels a little, and less
    the further the car slides, so that holding the key holds the slide."""
    push = p.max_accel * max(1 - max(vx, 0.0) / p.max_speed, 0.1)  # m/s² at full gas
    enough = min(REAR_SHARE * p.mu * GRAVITY / push, 1.0)
    slide = abs(math.atan2(vy, vx)) if vx > 1.0 else 0.0
    left = 1 - (slide - LIGHT_SLIDE) / (DEEP_SLIDE - LIGHT_SLIDE)
    return enough * min(max(left, 0.3), 1.0)


def keyboard_controls(keys: Keys) -> np.ndarray:
    """(steer, throttle, handbrake) in the env's action format. Positive steer is left."""
    steer = keys.left - keys.right
    throttle = keys.up - keys.down  # down brakes, then reverses when stopped
    return np.array([steer, throttle, keys.handbrake], dtype=float)
