"""`simulator/env.py`: `BatchedEnv` in JAX, thousands of cars each on its own track.

`reset` and `step` are pure and jit-compile; the NumPy env works out everything static.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sdc.settings import SettingsError
from sdc.simulator import rewards
from sdc.simulator.car import Car
from sdc.simulator.car_condition import (
    BRAKE_FAILURE,
    HIDDEN,
    NEVER,
    PULL,
    SENSITIVITY,
    motion_inputs,
    onset_steps,
)
from sdc.simulator.collision import outline_samples
from sdc.simulator.env import BatchedEnv, End
from sdc.simulator.lidar import sectors
from sdc.simulator.obstacles import (
    PERSON,
    ObstacleSettings,
    car_coming,
    cross,
    where_people_are,
)
from sdc.simulator.physics import GRAVITY, STOP_SPEED, drift_params, grip_params
from sdc.simulator.senses import OBS_LIMIT
from sdc.simulator.settings import EnvSettings
from sdc.simulator.track import Track

from . import collision, lidar
from .physics import Cars, rear_slip_angle, step_drift, step_grip
from .track import NO_DISC, NOBODY, pose_at, project, stack_tracks, wrap

DISTURBANCE = ("disturb_at", "pull", "brake_kept", "gain", "hidden")  # `Cars` fields


class Step(NamedTuple):
    obs: jax.Array  # after resets
    terms: jax.Array  # (cars, len(rewards.TERMS))
    terminated: jax.Array
    truncated: jax.Array
    final_obs: jax.Array  # what each car saw as its episode ended
    end: jax.Array
    episode_progress: jax.Array  # metres, of the episode that just ended or so far
    episode_laps: jax.Array  # the same in laps of its track


class GpuEnv:
    """Static settings and device arrays; `reset` and `step` are pure and jit-compile."""

    def __init__(
        self,
        car: Car,
        tracks: list[Track],
        settings: EnvSettings,
        cars: int,
        seed: int = 0,
        sliding_start: float = 0.0,
    ) -> None:
        s = self.settings = settings
        self.sliding_start = sliding_start  # share of the drives that begin in a slide
        if s.observation != "sim" or s.action_delay or s.observation_delay:
            raise SettingsError("the JAX env has the 'sim' observation and no delays")
        if (
            s.randomise.replace(grip=(1.0, 1.0), told=True).active
            or (s.obstacles.speed[1] > 0 and not s.obstacles.crossing)
            or s.lidar.sweep
        ):
            raise SettingsError(
                "the JAX env randomises only grip, its obstacles stand still or cross the road, "
                "and it has no LiDAR sweep"
            )
        self.n = cars
        self.tracks, self.res = stack_tracks(tracks, s, seed)
        # the NumPy env works out everything that doesn't change, the context included
        ref = BatchedEnv(car, tracks[0], s.replace(cars=1, obstacles=ObstacleSettings()), seed=0)
        self.params = p = ref.params
        self.obs_size, self.context_size = ref.obs_size, ref.context_size
        self.frame_size = ref.frame_size
        self.history, self.stride = s.history, s.history_stride
        self.context = jnp.asarray(np.tile(ref.context, (cars, 1)))
        # the car's part and the drift flag; the reward weights follow, per car (`contexts`)
        self.car_context = jnp.asarray(ref.context[0, : -len(rewards.TERMS)])
        # with random grip the car knows its own, as the NumPy env tells it (context column 3)
        self.grip_slot = 3 if s.randomise.active and s.randomise.told else None
        self.mu = p.mu
        self.weights = s.rewards.vector()
        self.grip = tuple(float(v) for v in grip_params(p))
        self.drift = tuple(float(v) for v in drift_params(p, s.blend_speed))
        self.max_yaw_rate = ref.senses.max_yaw_rate
        self.samples = jnp.asarray(outline_samples(car.footprint, s.collision_spacing))
        self.radius = float(np.max(np.linalg.norm(np.asarray(self.samples), axis=1)))
        self.mount = ref.senses.lidar.mount
        self.angles, self.half = map(jnp.asarray, sectors(s.lidar))
        self.scan_every = ref.senses.scan_every
        self.dt, self.agent_dt = ref.dt, ref.agent_dt

    # --- the simulator pieces, on this env's tracks and car ---

    def clearance(self, c: Cars) -> jax.Array:
        return collision.clearance(self.tracks, self.res, self.samples, self.radius, c)

    def layout(self, c: Cars, key: jax.Array) -> Cars:
        """The cars with obstacles for a new episode: one of their track's layouts, without
        those within `ObstacleSettings.clear` of where they start."""
        tr, crossing = self.tracks, self.settings.obstacles.crossing
        bank, nothing = (tr.people, NOBODY) if crossing else (tr.discs, NO_DISC)
        found = bank[c.track, jax.random.randint(key, (self.n,), 0, bank.shape[1])]
        d = where_people_are(found, jnp) if crossing else found
        near = jnp.hypot(d[..., 0] - c.x[:, None], d[..., 1] - c.y[:, None])
        gone = (near < self.settings.obstacles.clear)[..., None]
        found = jnp.where(gone, jnp.asarray(nothing, found.dtype), found)
        if crossing:
            return c._replace(people=found, discs=where_people_are(found, jnp))
        return c._replace(discs=found)

    def people_cross(self, c: Cars) -> Cars:
        """`BatchedEnv._people_cross`, where every car has people of its own."""
        one = lambda v: v[:, None]  # noqa: E731
        length = self.tracks.length[c.track]
        look = self.settings.obstacles.look_ahead
        coming = car_coming(c.people, one(c.s), one(c.direction), one(c.vx), one(length), look)
        people = cross(c.people, coming, (one(c.x), one(c.y)), self.agent_dt, jnp)
        return c._replace(people=people, discs=where_people_are(people, jnp))

    def lidar(self, c: Cars, key: jax.Array | None = None) -> jax.Array:
        return lidar.scan(
            self.tracks, self.res, self.settings.lidar, self.mount, self.angles, c, key, self.half
        )

    def observe(self, c: Cars, key: jax.Array) -> jax.Array:
        """`BatchedEnv._observe` for the "sim" observation."""
        s, p, tr = self.settings, self.params, self.tracks
        motion = jnp.stack(
            [c.vx / p.max_speed, c.vy / p.max_speed, c.yaw_rate / self.max_yaw_rate], axis=1
        )
        if s.motion_noise > 0:
            motion = motion + s.motion_noise * jax.random.normal(key, motion.shape, motion.dtype)
        heading = tr.heading[c.track, c.segment] + jnp.where(c.direction < 0, math.pi, 0.0)
        error = wrap(c.yaw - heading)
        middle = c.lateral * c.direction / (tr.width[c.track, c.segment] / 2)
        obs = jnp.concatenate(
            [
                c.scan / s.lidar.max_range,
                motion,
                (c.steer / p.max_steer)[:, None],
                c.controls[:, 1:3],
                *([(error / math.pi)[:, None], middle[:, None]] if s.told_road else []),
                *([((c.wheel - c.vx) / p.max_speed)[:, None]] if s.feel_wheelspin else []),
            ],
            axis=1,
        )
        obs = jnp.clip(obs, -OBS_LIMIT, OBS_LIMIT).astype(jnp.float32)
        if s.disturbances.active:  # sensor dropout
            dark = c.hidden & (c.steps >= c.disturb_at[:, HIDDEN])[:, None]
            obs = jnp.where(dark, 0.0, obs)
        return obs

    def disturbances(self, key: jax.Array) -> tuple[jax.Array, ...]:
        """`BatchedEnv._draw_disturbances` for every car: `Cars`' disturbance fields."""
        s, d, n = self.settings, self.settings.disturbances, self.n
        if not d.active:
            return self._undisturbed()
        k = jax.random.split(key, 10)
        lo, hi = onset_steps(s)
        at = jax.random.randint(k[0], (n, 4), lo, hi + 1, jnp.int32)
        chance = jnp.array([d.pull, d.brake_failure, d.sensitivity, d.hidden])
        happens = jax.random.uniform(k[1], (n, 4)) < chance
        uniform = lambda key, lo_hi, shape=(n,): jax.random.uniform(  # noqa: E731
            key, shape, minval=lo_hi[0], maxval=lo_hi[1]
        )
        side = jnp.where(jax.random.bernoulli(k[3], 0.5, (n,)), 1.0, -1.0)
        beams = s.lidar.beams
        share = uniform(k[6], d.hidden_beams)
        rank = jnp.argsort(jnp.argsort(jax.random.uniform(k[7], (n, beams)), axis=1), axis=1)
        motion = jax.random.uniform(k[8], (n,)) < d.hidden_motion
        hidden = jnp.concatenate(
            [
                rank < jnp.round(share * beams)[:, None],
                jnp.repeat(motion[:, None], motion_inputs(s), axis=1),
                jnp.zeros((n, self.frame_size - beams - motion_inputs(s)), bool),
            ],
            axis=1,
        )
        return (
            jnp.where(happens, at, NEVER),
            uniform(k[2], d.pull_size) * side,
            uniform(k[4], d.brake_kept),
            jnp.stack([uniform(k[5], d.steer_gain), uniform(k[9], d.throttle_gain)], 1),
            hidden,
        )

    def _undisturbed(self) -> tuple[jax.Array, ...]:
        n = self.n
        return (
            jnp.full((n, 4), NEVER, jnp.int32),
            jnp.zeros(n),
            jnp.ones(n),
            jnp.ones((n, 2)),
            jnp.zeros((n, self.frame_size), bool),
        )

    def _disturb(self, c: Cars, u: jax.Array) -> jax.Array:
        """`BatchedEnv._disturb`: the controls that reach the car."""
        on = c.steps[:, None] >= c.disturb_at
        gain = jnp.where(on[:, SENSITIVITY, None], c.gain, 1.0)
        pull = jnp.where(on[:, PULL], c.pull, 0.0)
        steer = jnp.clip(u[:, 0] * gain[:, 0] + pull, -1.0, 1.0)
        throttle = jnp.clip(u[:, 1] * gain[:, 1], -1.0, 1.0)
        kept = jnp.where(on[:, BRAKE_FAILURE], c.brake_kept, 1.0)
        braking = (throttle < 0) & (c.vx > STOP_SPEED)
        throttle = jnp.where(braking, throttle * kept, throttle)
        return jnp.stack([steer, throttle, u[:, 2] * kept], axis=1)

    def _place(self, c: Cars, mask: jax.Array, key: jax.Array) -> Cars:
        """Fresh episodes for the masked cars: a random track, start point and direction."""
        s, tr, n = self.settings, self.tracks, self.n
        k1, k2, k3 = jax.random.split(key, 3)
        track = jax.random.randint(k1, (n,), 0, tr.length.shape[0])
        if s.random_start:
            start = jax.random.uniform(k2, (n,)) * tr.length[track]
        else:
            raise SettingsError("the JAX env starts cars at random points")
        direction = (
            jnp.where(jax.random.bernoulli(k3, 0.5, (n,)), 1.0, -1.0)
            if s.both_directions
            else jnp.ones(n)
        )
        moving: dict[str, jax.Array] = {}
        nose: jax.Array | float = 0.0
        if self.sliding_start > 0:
            start, nose, moving = self._sliding(jax.random.fold_in(key, 4), track, start, direction)
        x, y, yaw, i = pose_at(tr, track, start, direction)
        yaw = wrap(yaw + nose)
        seg, arc, lat = project(tr, track, x, y, i)
        zero = jnp.zeros(n)
        fresh = Cars(
            x, y, yaw, *(zero for _ in range(8)),
            track=track, segment=seg, s=arc, lateral=lat, direction=direction,
            travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros(n, jnp.int32),
            scan=jnp.zeros_like(c.scan), controls=jnp.zeros_like(c.controls),
            # a key of its own, so the draws above stay what they were without disturbances
            **dict(zip(DISTURBANCE, self.disturbances(jax.random.fold_in(key, 1)), strict=True)),
            grip=jax.random.uniform(
                jax.random.fold_in(key, 2), (n,), minval=s.randomise.grip[0],
                maxval=s.randomise.grip[1],
            ),
            discs=c.discs,
            people=c.people,
            past=c.past,
        )  # fmt: skip
        fresh = self.layout(fresh, jax.random.fold_in(key, 3))._replace(**moving)
        pick = lambda new, old: jnp.where(  # noqa: E731
            mask.reshape(mask.shape + (1,) * (old.ndim - 1)), new, old
        )
        return jax.tree.map(pick, fresh, c)

    def _sliding(self, key: jax.Array, track: jax.Array, start: jax.Array, way: jax.Array) -> Any:
        """Where a drive that begins in a slide starts, and how the car is moving there: in a
        corner, along the road, with its nose turned in. `start` is where it would have been."""
        tr, p, n = self.tracks, self.params, self.n
        k1, k2, k3 = jax.random.split(key, 3)

        def turning(s: jax.Array) -> jax.Array:
            """How sharply the road turns there, 1/m, positive to the left."""
            before, after = (pose_at(tr, track, s + d * way, way)[2] for d in (-0.4, 0.4))
            return wrap(after - before) / 0.8

        # the sharpest of a few random spots
        spots = jax.random.uniform(k1, (8, n)) * tr.length[track]
        bends = jax.vmap(turning)(spots)
        best = jnp.argmax(jnp.abs(bends), axis=0)
        spot, bend = spots[best, jnp.arange(n)], bends[best, jnp.arange(n)]

        angle, pace = (jax.random.uniform(k, (n,)) for k in (k2, k3))
        side = jnp.where(bend < 0, -1.0, 1.0)
        nose = side * jnp.radians(10 + 30 * angle)
        limit = jnp.sqrt(p.mu * GRAVITY / jnp.maximum(jnp.abs(bend), 0.15))
        speed = jnp.minimum((0.6 + 0.3 * pace) * limit, 5.0)
        vx, vy, spin = speed * jnp.cos(nose), -speed * jnp.sin(nose), speed * bend
        # steering into the slide, the front tyres just biting, the rear wheels spinning
        front = jnp.arctan2(vy + p.lf * spin, vx)
        moving = {
            "vx": vx,
            "vy": vy,
            "yaw_rate": spin,
            "steer": jnp.clip(front + 0.08 * side, -p.max_steer, p.max_steer),
            "drive": jnp.full(n, 0.5),
            "slip_f": 0.08 * side,
            "slip_r": -jnp.arctan2(vy - p.lr * spin, vx),
            "wheel": 1.3 * vx,
        }
        slides = jax.random.bernoulli(jax.random.fold_in(key, 4), self.sliding_start, (n,))
        moving = {k: jnp.where(slides, v, 0.0) for k, v in moving.items()}
        return jnp.where(slides, spot, start), jnp.where(slides, nose, 0.0), moving

    # --- public ---

    def reset(self, key: jax.Array) -> tuple[Cars, jax.Array]:
        n, beams = self.n, self.settings.lidar.beams
        zero = jnp.zeros(n)
        slots = max(self.tracks.people.shape[2], self.tracks.discs.shape[2])
        blank = Cars(
            *(zero for _ in range(11)), track=jnp.zeros(n, jnp.int32),
            segment=jnp.zeros(n, jnp.int32), s=zero, lateral=zero, direction=jnp.ones(n),
            travelled=zero, best=zero, stall_time=zero, steps=jnp.zeros(n, jnp.int32),
            scan=jnp.zeros((n, beams)), controls=jnp.zeros((n, 3)),
            **dict(zip(DISTURBANCE, self._undisturbed(), strict=True)),
            grip=jnp.ones(n),
            past=jnp.zeros((n, self.history * self.stride, self.frame_size)),
            discs=jnp.broadcast_to(jnp.asarray(NO_DISC), (n, slots, 3)),
            people=jnp.zeros((n, self.tracks.people.shape[2], len(PERSON))),
        )  # fmt: skip
        k1, k2, k3 = jax.random.split(key, 3)
        c = self._place(blank, jnp.ones(n, bool), k1)
        c = c._replace(scan=self.lidar(c, k3))
        frame = self.observe(c, k2)
        c = c._replace(past=jnp.repeat(frame[:, None], self.history * self.stride, axis=1))
        return c, self.with_history(frame, c.past)

    def step(self, c: Cars, actions: jax.Array, key: jax.Array) -> tuple[Cars, Step]:
        """`BatchedEnv.step` with (cars, 3) actions: steer, throttle -1..1, handbrake 0..1."""
        s, p, tr = self.settings, self.params, self.tracks
        u = jnp.clip(actions, -1.0, 1.0)
        u = u.at[:, 2].set(jnp.maximum(u[:, 2], 0.0))
        if s.drift:
            found = tr.patches[c.track]  # (cars, K, 4)
            dist = jnp.hypot(c.x[:, None] - found[..., 0], c.y[:, None] - found[..., 1])
            inside = jnp.clip(1 - dist / found[..., 2], 0.0, 1.0)
            mu = self.drift[5] * c.grip * jnp.min(1 - inside * (1 - found[..., 3]), axis=1)
        # what reaches the wheels; the policy (and the jerk term) see what it chose
        w = self._disturb(c, u) if s.disturbances.active else u

        def substep(_: int, carry: tuple[Cars, jax.Array, jax.Array]) -> Any:
            c, crash, _gap = carry
            if s.drift:
                c = step_drift(c, w, self.drift, mu, self.dt)
            else:
                c = step_grip(c, w, self.grip, self.dt)
            gap = self.clearance(c)
            hit = gap <= 0
            c = c._replace(
                vx=jnp.where(hit, 0.0, c.vx),
                vy=jnp.where(hit, 0.0, c.vy),
                yaw_rate=jnp.where(hit, 0.0, c.yaw_rate),
            )
            return c, crash | hit, gap

        before = c
        if s.obstacles.crossing:
            c = self.people_cross(c)
        start = (c, jnp.zeros(self.n, bool), jnp.zeros(self.n))
        c, crash, gap = jax.lax.fori_loop(0, s.substeps, substep, start)
        c = c._replace(controls=u)
        # comfort, as rewards.jerk_term and g_force_term: the IMU's body acceleration
        jerk = jnp.abs(u[:, 0] - before.controls[:, 0]) + jnp.abs(u[:, 1] - before.controls[:, 1])
        ax = (c.vx - before.vx) / self.agent_dt - c.vy * c.yaw_rate
        ay = (c.vy - before.vy) / self.agent_dt + c.vx * c.yaw_rate
        g = jnp.minimum(jnp.hypot(ax, ay) / GRAVITY, rewards.G_LIMIT) * self.agent_dt

        seg, arc, lat = project(tr, c.track, c.x, c.y, c.segment)
        length = tr.length[c.track]
        ds = arc - c.s
        progress = ((ds + length / 2) % length - length / 2) * c.direction
        travelled = c.travelled + progress
        gained = travelled >= c.best + s.stall_progress
        c = c._replace(
            segment=seg, s=arc, lateral=lat, travelled=travelled,
            best=jnp.where(gained, travelled, c.best),
            stall_time=jnp.where(gained, 0.0, c.stall_time + self.agent_dt),
            steps=c.steps + 1,
        )  # fmt: skip

        body_slip = jnp.abs(jnp.arctan2(c.vy, jnp.abs(c.vx) + 1e-9))
        spin = (body_slip > math.radians(s.drift_reward.spin_deg)) & (c.vx > s.blend_speed)
        stall = c.stall_time >= s.stall_seconds
        end = jnp.where(crash, End.CRASH, jnp.where(spin, End.SPIN, jnp.where(stall, End.STALL, 0)))
        terminated = end != End.NONE
        truncated = ~terminated & (c.steps >= s.max_steps)
        end = jnp.where(truncated, End.TIME, end)

        rear_slip = rear_slip_angle(c, p.lr)
        d = s.drift_reward
        lo, hi = math.radians(d.slip_min_deg), math.radians(d.slip_max_deg)
        controlled = jnp.clip((jnp.abs(rear_slip) - lo) / (hi - lo), 0.0, 1.0)
        if d.slip_over_deg:
            over, spun = math.radians(d.slip_over_deg), math.radians(d.spin_deg)
            controlled = jnp.minimum(
                controlled, jnp.clip((spun - jnp.abs(rear_slip)) / (spun - over), 0.0, 1.0)
            )
        drift = d.cap * controlled * jnp.maximum(c.vx, 0.0) * self.agent_dt
        if d.corners_only:
            left, right = tr.bends[c.track, seg].T
            left, right = (
                jnp.where(c.direction > 0, left, right),
                jnp.where(c.direction > 0, right, left),
            )
            bend = jnp.maximum(left, right)
            if d.tail_out:
                bend = jnp.where(rear_slip > 0, left, right)
            drift = drift * (2 * bend - 1)
        if d.swing_deg_s > 0:
            swing = (rear_slip - rear_slip_angle(before, p.lr)) / self.agent_dt
            steady = jnp.clip(1 - jnp.abs(swing) / math.radians(d.swing_deg_s), 0.0, 1.0)
            drift = jnp.where(drift > 0, drift * steady, drift)
        drift = jnp.where((progress > 0) & (c.vx > s.blend_speed) & s.drift, drift, 0.0)
        close = jnp.clip(1 - gap / s.room, 0.0, 1.0)
        wall = close**2 * jnp.maximum(c.vx, 0.0) * self.agent_dt
        failed = crash | spin | stall
        terms = jnp.stack(
            [progress, c.vx / p.max_speed, jnp.ones(self.n), failed, drift, jerk, g, wall], axis=1
        )
        k1, k2, k3, k4 = jax.random.split(key, 4)
        done = terminated | truncated
        episode_progress = c.travelled
        episode_laps = c.travelled / tr.length[c.track]
        # one LiDAR pass for both: the cars due a scan, and the ones starting over where they
        # start. The last observation of an ended episode keeps its previous scan
        final_obs = self.with_history(self.observe(c, k2), c.past)
        c = self._place(c, done, k3)
        due = (c.steps % self.scan_every == 0) | done
        c = c._replace(scan=jnp.where(due[:, None], self.lidar(c, k1), c.scan))
        frame = self.observe(c, k4)
        # a car starting over remembers standing where it starts, as `BatchedEnv.reset`
        past = jnp.where(done[:, None, None], frame[:, None], c.past)
        obs = self.with_history(frame, past)
        if self.history:
            c = c._replace(past=jnp.concatenate([past[:, 1:], frame[:, None]], axis=1))
        return c, Step(
            obs, terms, terminated, truncated, final_obs, end, episode_progress, episode_laps
        )

    def with_history(self, frame: jax.Array, past: jax.Array) -> jax.Array:
        """`BatchedEnv._with_history`: `frame` (cars, F), then every `stride`-th of the
        `past` (cars, history x stride, F) frames, newest first."""
        if not self.history:
            return frame
        size = past.shape[1]
        return jnp.concatenate(
            [frame, *(past[:, size - k * self.stride] for k in range(1, self.history + 1))],
            axis=1,
        )

    def contexts(self, weights: jax.Array, grip: jax.Array | None = None) -> jax.Array:
        """`BatchedEnv.context` for cars driving with their own reward weights (rows, T) and
        tyre grip factors (rows,)."""
        w = weights / jnp.abs(weights).sum(axis=-1, keepdims=True)
        car = jnp.broadcast_to(self.car_context, (*w.shape[:-1], self.car_context.shape[0]))
        if self.grip_slot is not None and grip is not None:
            car = car.at[..., self.grip_slot].set(self.mu * grip - 1)
        return jnp.concatenate([car, w], axis=-1).astype(jnp.float32)

    def reward(self, terms: jax.Array) -> jax.Array:
        """`rewards.combine` with the env's weights."""
        w = jnp.asarray(self.weights, terms.dtype)
        signs = jnp.asarray(rewards.SIGNS, terms.dtype)
        return (terms * w * signs).sum(axis=-1) / jnp.abs(w).sum()
