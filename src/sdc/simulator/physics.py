"""Car physics for many cars at once. Every state field is an array with one entry per car.

Grip model (drift off): kinematic bicycle at the centre of gravity. Tyres never slide, so the
rear slip angle is always zero.

Drift model (drift on): dynamic bicycle. Each axle's sideways force follows a simplified
Pacejka curve, F = mu N sin(C atan(B alpha)), which grows with slip, peaks and falls, so the
rear can break loose. Drive and brake forces share each tyre's grip with the sideways force
(friction circle), and the axle loads shift with acceleration (load transfer). The handbrake
pulls the rear wheels back in proportion; once that beats their grip they lock, and a locked
wheel spends all its grip on friction against the direction it slides in, so the rear swings
out. Tyres build slip over a relaxation length, and the motor follows the throttle with a lag.
A car with a `wheel_mass` goes one step further: its rear wheels have a speed of their own. The
motor spins them up, and the tyres push against the direction they really slide in, spinning
and sideways together. That is what lets a driver hold and steer a slide with the throttle.
Below the blend speed, and in reverse, it blends into the grip model, where the slip angles are
meaningless and the dynamic equations get stiff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
from numba import njit

from sdc.simulator.car import CarParams
from sdc.simulator.geometry import Array

ROLLING_DRAG = 0.15  # 1/s, slows a coasting car
GRAVITY = 9.81
STOP_SPEED = 0.05  # m/s, below this a braking car is treated as stopped


@dataclass
class CarState:
    x: Array
    y: Array
    yaw: Array
    vx: Array  # forward speed in the car frame
    vy: Array  # sideways speed in the car frame, positive = left
    yaw_rate: Array
    steer: Array  # actual front wheel angle, rad
    drive: Array  # throttle as the motor delivers it, following the command with a lag
    slip_f: Array  # front and rear slip angles the tyres have built up (relaxation), rad
    slip_r: Array
    wheel: Array  # rear wheel speed at the tyre: 0 locked, above `vx` spinning

    @classmethod
    def zeros(cls, n: int) -> CarState:
        return cls(*(np.zeros(n) for _ in fields(cls)))

    def __len__(self) -> int:
        return len(self.x)

    def copy(self) -> CarState:
        return CarState(*(getattr(self, f.name).copy() for f in fields(self)))

    def subset(self, mask: np.ndarray) -> CarState:
        return CarState(*(getattr(self, f.name)[mask] for f in fields(self)))

    def assign(self, mask: np.ndarray, part: CarState) -> None:
        """Write `part` (from `subset(mask)`) back into the masked cars."""
        for f in fields(self):
            getattr(self, f.name)[mask] = getattr(part, f.name)

    def reset(self, mask: np.ndarray, x: Array, y: Array, yaw: Array) -> None:
        """Put the masked cars at new poses, standing still."""
        self.x[mask], self.y[mask], self.yaw[mask] = x, y, yaw
        for name in ("vx", "vy", "yaw_rate", "steer", "drive", "slip_f", "slip_r", "wheel"):
            getattr(self, name)[mask] = 0.0


@dataclass
class Controls:
    steer: Array  # -1..1, target steering as a fraction of max, positive = left
    throttle: Array  # -1..1, negative brakes and then reverses
    handbrake: Array  # 0..1, how hard it is pulled

    @classmethod
    def zeros(cls, n: int) -> Controls:
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))

    def subset(self, mask: np.ndarray) -> Controls:
        return Controls(self.steer[mask], self.throttle[mask], self.handbrake[mask])


@njit(cache=True)
def accel_along_path(
    speed: float,
    throttle: float,
    handbrake: float,
    max_speed: float,
    max_reverse_speed: float,
    max_accel: float,
    max_brake: float,
    drag: float,
) -> float:
    """Acceleration along the direction of travel, before the stop/limit clamps.

    The motor's push falls linearly with speed, like a DC motor's, and is sized so full
    throttle balances the drag exactly at `max_speed`: the top speed is the real one."""
    throttle = min(max(throttle, -1.0), 1.0)
    accel = 0.0
    if throttle > 0:
        # drive, or brake if we're rolling backwards
        if speed < -STOP_SPEED:
            accel = throttle * max_brake
        else:
            free = _free_speed(max_speed, max_accel, drag)
            accel = throttle * max_accel * (1 - speed / free)
    elif throttle < 0:
        # brake while rolling forward, otherwise reverse
        if speed > STOP_SPEED:
            accel = throttle * max_brake
        else:
            free = _free_speed(max_reverse_speed, max_accel, drag)
            accel = throttle * max_accel * (1 - abs(speed) / free)
    # in the grip model the handbrake is just a rear brake
    direction = (speed > 0) - (speed < 0)
    accel -= direction * min(max(handbrake, 0.0), 1.0) * 0.5 * max_brake
    return accel - ROLLING_DRAG * speed - drag * speed * abs(speed)


@njit(cache=True)
def _free_speed(top: float, max_accel: float, drag: float) -> float:
    """Speed at which the motor stops pushing, so that it still beats the drag up to `top`."""
    resist = ROLLING_DRAG * top + drag * top * top
    return top / (1 - min(resist / max_accel, 0.9))


@njit(cache=True)
def _follow(value: float, target: float, rate: float) -> float:
    """One step of a first-order lag; `rate` is dt over the time constant."""
    return value + (target - value) * min(rate, 1.0)


@njit(cache=True)
def _turn_wheels(steer: float, wanted: float, max_steer: float, max_step: float) -> float:
    """The front wheels' new angle: they move towards the wanted one like a servo, at most
    `max_step` at a time."""
    target = min(max(wanted, -1.0), 1.0) * max_steer
    return steer + min(max(target - steer, -max_step), max_step)


@njit(cache=True)
def _roll(
    vx: float,
    steer: float,
    drive: float,
    handbrake: float,
    lr: float,
    wheelbase: float,
    max_speed: float,
    max_reverse: float,
    max_accel: float,
    max_brake: float,
    drag: float,
    dt: float,
) -> tuple[float, float]:
    """The next speed of a car whose tyres never slide, and the angle it moves at (from its
    nose). Both are measured at the centre of gravity."""
    angle = math.atan(lr / wheelbase * math.tan(steer))
    speed = vx / math.cos(angle)
    accel = accel_along_path(
        speed, drive, handbrake, max_speed, max_reverse, max_accel, max_brake, drag
    )
    new_speed = speed + accel * dt
    # braking or drag stops the car at zero instead of pushing it the other way,
    # unless the driver is holding brake at a standstill to reverse
    reversing = drive < 0 and speed <= STOP_SPEED
    if new_speed * speed < 0 and not reversing:
        new_speed = 0.0
    return min(max(new_speed, -max_reverse), max_speed), angle


@njit(cache=True)
def _wrapped(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True)
def _grip(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    yaw_rate: np.ndarray,
    steer: np.ndarray,
    drive: np.ndarray,
    steer_in: np.ndarray,
    throttle: np.ndarray,
    handbrake: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> None:
    for i in range(x.shape[0]):
        lr, wheelbase, max_steer, max_steer_rate = p[i, 0], p[i, 1], p[i, 2], p[i, 3]
        max_speed, max_reverse, max_accel, max_brake = p[i, 4], p[i, 5], p[i, 6], p[i, 7]
        drag, motor_lag = p[i, 8], p[i, 9]
        drive[i] = _follow(drive[i], throttle[i], dt / motor_lag if motor_lag > 0 else 1.0)
        steer[i] = _turn_wheels(steer[i], steer_in[i], max_steer, max_steer_rate * dt)
        speed, angle = _roll(
            vx[i], steer[i], drive[i], handbrake[i], lr, wheelbase,
            max_speed, max_reverse, max_accel, max_brake, drag, dt,
        )  # fmt: skip

        heading = yaw[i] + angle
        x[i] += speed * math.cos(heading) * dt
        y[i] += speed * math.sin(heading) * dt
        yaw_rate[i] = speed * math.sin(angle) / lr
        yaw[i] = _wrapped(yaw[i] + yaw_rate[i] * dt)
        vx[i] = speed * math.cos(angle)
        vy[i] = speed * math.sin(angle)


# the numbers each model needs, in the order its compiled loop reads them
GRIP_ORDER = (
    "lr", "wheelbase", "max_steer", "max_steer_rate", "max_speed", "max_reverse_speed",
    "max_accel", "max_brake", "drag", "motor_lag",
)  # fmt: skip
DRIFT_ORDER = (
    "lf", "lr", "wheelbase", "mass", "yaw_inertia", "mu", "tyre_b", "tyre_c", "max_steer",
    "max_steer_rate", "max_speed", "max_reverse_speed", "max_accel", "max_brake", "blend_speed",
    "cg_height", "drag", "motor_lag", "handbrake", "relaxation", "width", "load_sensitivity",
    "drive_front", "brake_front", "wheel_mass", "front_grip",
)  # fmt: skip
GRIP = {name: i for i, name in enumerate(GRIP_ORDER)}  # a number's column, by name
DRIFT = {name: i for i, name in enumerate(DRIFT_ORDER)}


def grip_params(p: CarParams) -> np.ndarray:
    """The numbers `step_grip` needs, packed for the compiled loop."""
    return np.array([getattr(p, name) for name in GRIP_ORDER])


def step_grip(state: CarState, controls: Controls, p: CarParams | np.ndarray, dt: float) -> None:
    """Advance the grip model by `dt` seconds (semi-implicit Euler: speed first, then pose).

    Pass `grip_params(p)` instead of `p` in hot loops to skip packing it every call.
    """
    packed = grip_params(p) if isinstance(p, CarParams) else p
    _grip(
        state.x,
        state.y,
        state.yaw,
        state.vx,
        state.vy,
        state.yaw_rate,
        state.steer,
        state.drive,
        np.asarray(controls.steer, dtype=np.float64),
        np.asarray(controls.throttle, dtype=np.float64),
        np.asarray(controls.handbrake, dtype=np.float64),
        per_car(packed, len(state)),
        dt,
    )
    state.wheel[:] = state.vx  # the grip model's wheels never lock or spin


def per_car(packed: np.ndarray, n: int) -> np.ndarray:
    """Packed parameters as one row per car: (k,) is shared by all, (n, k) given per car."""
    if packed.ndim == 2:
        return packed
    return np.ascontiguousarray(np.broadcast_to(packed, (n, len(packed))))


@njit(cache=True)
def _axle_mu(mu: float, load: float, static: float, shift: float, sensitivity: float) -> float:
    """Friction of an axle's two tyres together when `shift` newtons move from one to the
    other: each tyre's friction falls with its load, so the pair grips less than one."""
    total = 0.0
    for n in (load / 2 + shift, load / 2 - shift):
        n = max(n, 0.0)
        total += max(mu * (1 - sensitivity * (n / (static / 2) - 1)), 0.2 * mu) * n
    return total / max(load, 1e-9)


@njit(cache=True)
def _tyre_force(alpha: float, load: float, mu: float, b: float, c: float) -> float:
    return mu * load * math.sin(c * math.atan(b * alpha))


@njit(cache=True)
def _slide(
    u: float,
    v: float,
    r: float,
    steer: float,
    drive: float,
    handbrake: float,
    slip_f: float,
    slip_r: float,
    p: np.ndarray,
    dt: float,
) -> tuple[float, float, float, bool, float]:
    """One step of a car whose tyres can slide. `u`, `v` and `r` are its forward speed,
    sideways speed and turning. Returns the new ones, whether the handbrake has locked the
    rear wheels, and how much they spin."""
    lf, lr, wheelbase, mass, inertia = p[0], p[1], p[2], p[3], p[4]
    mu, tyre_b, tyre_c = p[5], p[6], p[7]
    max_speed, max_reverse, max_accel, max_brake = p[10], p[11], p[12], p[13]
    cg_height, drag, handbrake_strength = p[15], p[16], p[18]
    width, sensitivity, drive_front, brake_front = p[20], p[21], p[22], p[23]
    front_grip = p[25]

    # what the motor and brakes ask for along the car
    along = accel_along_path(u, drive, 0.0, max_speed, max_reverse, max_accel, max_brake, drag)
    force = mass * along

    # the load on each axle: weight moves to the front under braking, to the rear under power
    weight = mass * GRAVITY
    static_f, static_r = weight * lr / wheelbase, weight * lf / wheelbase
    shift = mass * along * cg_height / wheelbase
    load_f = max(static_f - shift, 0.1 * mass * GRAVITY)
    load_r = max(static_r + shift, 0.1 * mass * GRAVITY)
    # sideways, the outer tyre of each axle takes load from the inner one
    side = mass * u * r * cg_height / (0.85 * width)
    mu_f = _axle_mu(mu * front_grip, load_f, static_f, side * lr / wheelbase / 2, sensitivity)
    mu_r = _axle_mu(mu, load_r, static_r, side * lf / wheelbase / 2, sensitivity)
    limit_f, limit_r = mu_f * load_f, mu_r * load_r  # the most each axle can push

    # share the force between the axles
    if force >= 0:
        fx_f, fx_r = force * drive_front, force * (1 - drive_front)
    else:
        # brakes split by load (ideal) or with the fixed bias of real brake lines
        front = load_f / (load_f + load_r) if brake_front < 0 else brake_front
        fx_f, fx_r = force * front, force * (1 - front)
    # the handbrake pulls the rear wheels back, and locks them once it beats the grip
    handbrake_force = handbrake * handbrake_strength * mu * static_r
    locked = handbrake_force >= limit_r
    if handbrake > 0 and u > STOP_SPEED:
        fx_r -= handbrake_force

    # front tyres: what driving or braking doesn't use is left for cornering
    fx_f = min(max(fx_f, -limit_f), limit_f)
    fy_f = _tyre_force(slip_f, load_f, mu_f, tyre_b, tyre_c)
    room = math.sqrt(max(limit_f * limit_f - fx_f * fx_f, 0.0))
    fy_f = min(max(fy_f, -room), room)

    spin = 0.0
    if locked:
        # locked wheels just rub against the direction they slide in
        slide_x, slide_y = u, v - lr * r
        slide = math.hypot(slide_x, slide_y) + 1e-9
        fx_r = -limit_r * slide_x / slide
        fy_r = -limit_r * slide_y / slide
    else:
        # what the tyre can't pass to the road spins the wheel up
        spin = min(max(fx_r - limit_r, 0.0) / limit_r, 1.0)
        fx_r = min(max(fx_r, -limit_r), limit_r)
        fy_r = _tyre_force(slip_r, load_r, mu_r, tyre_b, tyre_c)
        room = math.sqrt(max(limit_r * limit_r - fx_r * fx_r, 0.0))
        fy_r = min(max(fy_r, -room), room)

    # the forces change the car's speed and turning
    c, s = math.cos(steer), math.sin(steer)
    du = (fx_r + fx_f * c - fy_f * s) / mass + v * r
    dv = (fy_r + fy_f * c + fx_f * s) / mass - u * r
    dr = (lf * (fy_f * c + fx_f * s) - lr * fy_r) / inertia
    return min(u + du * dt, max_speed), v + dv * dt, r + dr * dt, locked, spin


@njit(cache=True)
def _power_slide(
    u: float,
    v: float,
    r: float,
    steer: float,
    drive: float,
    handbrake: float,
    slip_f: float,
    slip_r: float,
    wheel: float,
    p: np.ndarray,
    dt: float,
) -> tuple[float, float, float, float]:
    """`_slide` for a car whose rear wheels have a speed of their own, `wheel`. Returns the
    new forward speed, sideways speed, turning and wheel speed."""
    lf, lr, wheelbase, mass, inertia = p[0], p[1], p[2], p[3], p[4]
    mu, tyre_b, tyre_c = p[5], p[6], p[7]
    max_speed, max_accel, max_brake = p[10], p[12], p[13]
    cg_height, drag, handbrake_strength = p[15], p[16], p[18]
    width, sensitivity, brake_front = p[20], p[21], p[23]
    wheel_mass, front_grip = p[24], p[25]

    # the motor pushes the wheels, not the car, and less the faster they turn. Pulling the
    # handbrake takes it off them, as a drifter does with the clutch
    push = max(1 - wheel / _free_speed(max_speed, max_accel, drag), 0.0)
    motor = mass * max_accel * min(max(drive, 0.0), 1.0) * push * (1 - handbrake)
    brake = mass * max_brake * min(max(-drive, 0.0), 1.0)

    # the load on each tyre, as in `_slide`; the tyres can't pass on more than their grip
    weight = mass * GRAVITY
    static_f, static_r = weight * lr / wheelbase, weight * lf / wheelbase
    along = min(max(motor - brake, -mu * weight), mu * weight)
    shift = along * cg_height / wheelbase
    load_f = max(static_f - shift, 0.1 * weight)
    load_r = max(static_r + shift, 0.1 * weight)
    side = mass * u * r * cg_height / (0.85 * width)
    mu_f = _axle_mu(mu * front_grip, load_f, static_f, side * lr / wheelbase / 2, sensitivity)
    mu_r = _axle_mu(mu, load_r, static_r, side * lf / wheelbase / 2, sensitivity)

    # front tyres: they only brake and steer
    front = load_f / (load_f + load_r) if brake_front < 0 else brake_front
    limit_f = mu_f * load_f
    fx_f = max(-brake * front, -limit_f)
    fy_f = _tyre_force(slip_f, load_f, mu_f, tyre_b, tyre_c)
    room = math.sqrt(max(limit_f * limit_f - fx_f * fx_f, 0.0))
    fy_f = min(max(fy_f, -room), room)

    # rear tyres: one force, along the direction the rubber slides over the road
    pace = max(u, 0.5)
    slip_x, slip_y = (wheel - u) / pace, math.tan(slip_r)
    slip = math.hypot(slip_x, slip_y) + 1e-9
    force = mu_r * load_r * math.sin(tyre_c * math.atan(tyre_b * slip))
    fx_r, fy_r = force * slip_x / slip, force * slip_y / slip

    # the wheels: the tyre pulls them back to the car's speed, so quickly that the step has to
    # count on its own effect (`grab`) to stay stable
    grab = wheel_mass + dt * force / (slip * pace)
    wheel += dt * (motor - fx_r) / grab
    stopping = brake * (1 - front) + handbrake * handbrake_strength * mu * static_r
    wheel = max(wheel - dt * stopping / grab, 0.0)

    c, s = math.cos(steer), math.sin(steer)
    air = ROLLING_DRAG * u + drag * u * abs(u)
    du = (fx_r + fx_f * c - fy_f * s) / mass - air + v * r
    dv = (fy_r + fy_f * c + fx_f * s) / mass - u * r
    dr = (lf * (fy_f * c + fx_f * s) - lr * fy_r) / inertia
    return min(u + du * dt, max_speed), v + dv * dt, r + dr * dt, wheel


@njit(cache=True)
def _drift(
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    yaw_rate: np.ndarray,
    steer: np.ndarray,
    drive: np.ndarray,
    slip_f: np.ndarray,
    slip_r: np.ndarray,
    wheel: np.ndarray,
    steer_in: np.ndarray,
    throttle: np.ndarray,
    handbrake: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> None:
    for i in range(x.shape[0]):
        lf, lr, wheelbase = p[i, 0], p[i, 1], p[i, 2]
        max_steer, max_steer_rate, max_speed, max_reverse = p[i, 8], p[i, 9], p[i, 10], p[i, 11]
        max_accel, max_brake, blend = p[i, 12], p[i, 13], p[i, 14]
        drag, motor_lag, relax = p[i, 16], p[i, 17], p[i, 19]
        steer[i] = _turn_wheels(steer[i], steer_in[i], max_steer, max_steer_rate * dt)
        drive[i] = _follow(drive[i], throttle[i], dt / motor_lag if motor_lag > 0 else 1.0)
        pull = min(max(handbrake[i], 0.0), 1.0)
        u, v, r = vx[i], vy[i], yaw_rate[i]

        # how the car would move if its tyres never slid: right at low speed
        speed, angle = _roll(
            u, steer[i], drive[i], pull, lr, wheelbase,
            max_speed, max_reverse, max_accel, max_brake, drag, dt,
        )  # fmt: skip
        vx[i] = speed * math.cos(angle)
        vy[i] = speed * math.sin(angle)
        yaw_rate[i] = speed * math.sin(angle) / lr

        # the tyres' slip angles, which build up over `relax` metres
        now_f = steer[i] - math.atan2(v + lf * r, abs(u) + 1e-6)
        now_r = -math.atan2(v - lr * r, abs(u) + 1e-6)
        follow = abs(u) * dt / relax if relax > 0 else 1.0
        slip_f[i] = _follow(slip_f[i], now_f, follow)
        slip_r[i] = _follow(slip_r[i], now_r, follow)

        # mix in the sliding model: nothing below 0.6 x blend speed or in reverse, all above it
        locked, spin = False, 0.0
        own_wheels = p[i, 24] > 0
        rolling = vx[i]
        w = min(max((u - 0.6 * blend) / (0.4 * blend), 0.0), 1.0)
        if w > 0:
            if own_wheels:
                new_u, new_v, new_r, turning = _power_slide(
                    u, v, r, steer[i], drive[i], pull, slip_f[i], slip_r[i], wheel[i], p[i], dt
                )
                rolling = w * turning + (1 - w) * rolling
            else:
                new_u, new_v, new_r, locked, spin = _slide(
                    u, v, r, steer[i], drive[i], pull, slip_f[i], slip_r[i], p[i], dt
                )
            vx[i] = w * new_u + (1 - w) * vx[i]
            vy[i] = w * new_v + (1 - w) * vy[i]
            yaw_rate[i] = w * new_r + (1 - w) * yaw_rate[i]
        if own_wheels:
            wheel[i] = rolling
        else:
            wheel[i] = 0.0 if locked else vx[i] * (1 + spin) + spin

        # the new speeds move the car
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        x[i] += (vx[i] * c - vy[i] * s) * dt
        y[i] += (vx[i] * s + vy[i] * c) * dt
        yaw[i] = _wrapped(yaw[i] + yaw_rate[i] * dt)


def drift_params(p: CarParams, blend_speed: float) -> np.ndarray:
    """The numbers `step_drift` needs, packed for the compiled loop."""
    numbers = vars(p) | {"blend_speed": blend_speed}
    if p.brake_front is None:
        numbers["brake_front"] = -1.0  # split the braking by load
    return np.array([numbers[name] for name in DRIFT_ORDER])


def step_drift(state: CarState, controls: Controls, packed: np.ndarray, dt: float) -> None:
    """Advance the drift model by `dt` seconds. `packed` comes from `drift_params`, one row
    for all cars or one per car."""
    _drift(
        state.x,
        state.y,
        state.yaw,
        state.vx,
        state.vy,
        state.yaw_rate,
        state.steer,
        state.drive,
        state.slip_f,
        state.slip_r,
        state.wheel,
        np.asarray(controls.steer, dtype=np.float64),
        np.asarray(controls.throttle, dtype=np.float64),
        np.asarray(controls.handbrake, dtype=np.float64),
        per_car(packed, len(state)),
        dt,
    )


def rear_slip_angle(state: CarState, p: CarParams) -> Array:
    """How much the rear tyres slide sideways. Exactly zero in the grip model."""
    vx = np.where(np.abs(state.vx) < 1e-6, 1e-6, state.vx)
    return np.arctan2(-(state.vy - p.lr * state.yaw_rate), np.abs(vx))
