"""The world the drivers live in: many cars on one track, all moved together.

`reset` puts every car on the track and `step` moves them all 1/20 of a second. Cars can't see
or hit each other; they are separate drives running side by side, so a driver learns from many
at once. A car whose drive ends starts a new one straight away.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from sdc.simulator import rewards
from sdc.simulator.car import Car
from sdc.simulator.car_condition import CarCondition, Tuning
from sdc.simulator.collision import clearance, outline_samples
from sdc.simulator.geometry import Array
from sdc.simulator.obstacles import (
    PERSON,
    car_coming,
    cross,
    headings,
    lay_obstacles,
    lay_people,
    walk,
    where_people_are,
)
from sdc.simulator.physics import (
    DRIFT,
    CarState,
    Controls,
    rear_slip_angle,
    step_drift,
    step_grip,
)
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.rewards import RewardWeights
from sdc.simulator.senses import Senses, delayed, frame_size
from sdc.simulator.settings import EnvSettings
from sdc.simulator.slippery_patches import grip_at, patches
from sdc.simulator.track import Track

# the built-in red car; other cars are described to the driver relative to it
REF_LENGTH, REF_WIDTH, REF_MASS, REF_SPEED = 0.9, 0.5, 9.45, 8.0

# the 30 choices of a driver that picks from a list (DDQN): steering, throttle, handbrake
STEER_LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
THROTTLE_LEVELS = (1.0, 0.0, -1.0)
DISCRETE_ACTIONS = np.array(
    [(s, t, h) for s in STEER_LEVELS for t in THROTTLE_LEVELS for h in (0.0, 1.0)]
)

# draws reward weights (k, len(rewards.TERMS)) and drift on/off (k,) for k cars starting a drive
ContextSampler = Callable[[np.random.Generator, int], tuple[Array, Array]]


START_GAP = 0.25  # metres between the wall and the outer cars of a start line


class End(IntEnum):
    """Why a drive ended."""

    NONE = 0
    CRASH = 1
    SPIN = 2
    STALL = 3
    FINISHED = 4  # reached the end of an open track
    TIME = 5  # nothing went wrong, the time was up


@dataclass
class Step:
    """What happened in one step, one row per car."""

    obs: np.ndarray  # what each driver sees now, float32; a new drive's if the last one ended
    reward: Array  # the terms added up with the car's weights
    terms: Array  # the separate reward terms, (cars, len(rewards.TERMS))
    terminated: np.ndarray  # the drive ended: crashed, spun, stalled or finished
    truncated: np.ndarray  # the drive ended because the time was up
    final_obs: np.ndarray  # what each driver saw last, before any new drive
    end: np.ndarray  # an `End` per car
    episode_steps: np.ndarray  # how long the drive has been, or was if it just ended
    episode_progress: Array  # metres driven along the track, likewise


class BatchedEnv:
    def __init__(
        self,
        car: Car,
        tracks: Track | TrackPool,
        settings: EnvSettings | None = None,
        seed: int | None = None,
    ) -> None:
        self.settings = s = settings or EnvSettings()
        self.car = car
        self.params = car.params()
        self.tracks = tracks
        self.track: Track = tracks if isinstance(tracks, Track) else tracks.tracks[0]
        self.patches = patches(self.track, s.surface)
        self.rng = np.random.default_rng(seed)
        self.n = s.cars
        self.dt = 1.0 / s.physics_hz
        self.agent_dt = 1.0 / s.agent_hz
        self.outline = outline_samples(car.footprint, s.collision_spacing)
        self.weights = s.rewards.vector()
        # set: each drive draws its own reward weights and drift on/off (training/goals.py)
        self.sampler: ContextSampler | None = None
        self.side_by_side = False  # cars that start together stand next to each other
        self.senses = Senses(car, s)
        self.condition = CarCondition(self.params, s, frame_size(s))
        self.frame_size = frame_size(s)
        self.obs_size = self.frame_size * (1 + s.history)
        self._car_facts = self._describe_car()
        self._clear()

    def _clear(self) -> None:
        n = self.n
        self.agent_steps = 0
        self.state = CarState.zeros(n)
        self.steps = np.zeros(n, dtype=np.int64)
        # where each car is on the track, and how far it has got
        self.direction = np.ones(n)  # 1 along the track, -1 the other way
        self.segment = np.full(n, -1, dtype=np.int64)
        self.s = np.zeros(n)
        self.lateral = np.zeros(n)
        self.travelled = np.zeros(n)
        self.best = np.zeros(n)
        self.stall_time = np.zeros(n)
        self.slip_before: Array = np.zeros(n)  # the rear slip angle a step ago
        self.gap = np.zeros(n)  # metres from the car to the nearest wall or obstacle
        # obstacles: x, y, radius
        self.discs: Array = np.zeros((0, 3))
        self.disc_velocity: Array = np.zeros((0, 2))
        self.people: Array = np.zeros((0, len(PERSON)))  # who they are, if they cross the road
        # what each car is rewarded for, and whether it can slide
        self.car_weights: Array = np.tile(self.weights, (n, 1))
        self.car_drift: np.ndarray = np.full(n, self.settings.drift)
        size = self.settings.action_delay + self.settings.randomise.extra_action_delay + 1
        self._actions: deque[Array] = deque([np.zeros((n, 3)) for _ in range(size)], size)
        self.last_controls: Array = np.zeros((n, 3))
        self.condition.like_new()
        self.senses.clear()

    # --- what the driver is told about its car and its goal ---

    @property
    def context(self) -> Array:
        """The car's size, weight and grip, drift on or off, and what it is rewarded for."""
        importance = self.car_weights / np.abs(self.car_weights).sum(axis=1, keepdims=True)
        drift = np.where(self.car_drift, 1.0, -1.0)[:, None]
        car = np.repeat(self._car_facts[None], self.n, axis=0)
        r = self.settings.randomise
        if r.active and r.told:
            p, factors = self.params, self.condition.factors
            car[:, 2] = p.mass * factors[:, 0] / REF_MASS - 1
            if self.settings.observation == "sim":
                car[:, 3] = p.mu * factors[:, 1] * self.condition.tuning.grip - 1
        return np.hstack([car, drift, importance]).astype(np.float32)

    @property
    def context_size(self) -> int:
        return len(self._car_facts) + 1 + len(rewards.TERMS)

    def _describe_car(self) -> Array:
        p = self.params
        facts = [p.length / REF_LENGTH - 1, p.width / REF_WIDTH - 1, p.mass / REF_MASS - 1]
        if self.settings.observation == "sim":
            facts.append(p.mu - 1)
        facts.append(p.max_speed / REF_SPEED - 1)
        return np.array(facts, dtype=np.float32)

    def set_rewards(self, weights: RewardWeights) -> None:
        """Change what every car is rewarded for, while it drives."""
        self.weights = weights.vector()
        self.car_weights[:] = self.weights

    def tune(self, tuning: Tuning) -> None:
        """Change every car's tyres, motor, brakes or steering while it drives. The driver isn't
        shown it, so it has to notice from how the car moves."""
        self.condition.tune(tuning)

    # --- starting drives ---

    def reset(self, seed: int | None = None, track: Track | None = None) -> np.ndarray:
        """Start every car on a new drive, on `track` or a random one from the pool. Returns
        what the drivers see."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if track is not None:
            self.track = track
        elif isinstance(self.tracks, TrackPool):
            self.track = self.tracks.sample(self.rng)
        self.patches = patches(self.track, self.settings.surface)
        self._clear()
        everyone = np.ones(self.n, dtype=bool)
        self._start_drives(everyone)
        if self.settings.obstacles.per_10m > 0:
            self._lay_obstacles()
            self.senses.frames.append(self._look(everyone))
        frame = self.senses.current(self.condition)
        for past in self.senses.past:
            past[:] = frame
        return self.senses.with_history(frame)

    def _start_drives(self, mask: np.ndarray) -> None:
        """Put the masked cars somewhere on the track, standing still."""
        k = int(mask.sum())
        start, direction = self._starting_points(k)
        poses = [
            self.track.pose_at(float(a), int(d)) for a, d in zip(start, direction, strict=True)
        ]
        x, y, yaw = np.array([(q.x, q.y, q.yaw) for q in poses]).T
        if self.side_by_side and not self.settings.random_start:
            side = self._start_line()[mask]
            x, y = x - side * np.sin(yaw), y + side * np.cos(yaw)
        self.state.reset(mask, x, y, yaw)
        self.direction[mask] = direction
        if self.sampler is not None:
            self.car_weights[mask], self.car_drift[mask] = self.sampler(self.rng, k)
        self.condition.new_drive(mask, self.rng)

        nowhere = np.full(k, -1, dtype=np.int64)
        self.segment[mask], self.s[mask], self.lateral[mask] = self.track.project_many(
            x, y, nowhere
        )
        self.travelled[mask] = self.best[mask] = self.stall_time[mask] = 0.0
        self.steps[mask] = 0
        self.last_controls[mask] = 0.0
        for actions in self._actions:
            actions[mask] = 0.0
        self.senses.start_over(mask)
        fresh = self._look(scanning=mask)
        for frame in self.senses.frames:
            frame[mask] = fresh[mask]

    def _start_line(self) -> Array:
        """How far left of the middle each car starts when they stand side by side."""
        room = float(np.min(self.track.width)) / 2 - self.params.width / 2 - START_GAP
        return np.linspace(-1, 1, self.n) * max(room, 0.0) if self.n > 1 else np.zeros(1)

    def _starting_points(self, k: int) -> tuple[Array, Array]:
        """Metres along the track and direction for `k` cars."""
        s, track, rng = self.settings, self.track, self.rng
        direction: Array

        def random_direction() -> Array:
            return np.asarray(rng.choice([-1.0, 1.0], k))

        if not track.closed:  # driven from one end to the other
            direction = random_direction() if s.both_directions else np.ones(k)
            start: Array = np.where(direction > 0, 0.0, track.length)
            return start + direction * self.params.length, direction  # nose inside the track
        if s.random_start:
            start = rng.uniform(0, track.length, k)
        else:
            start = np.full(k, float(track._s[track.spec.start_index]))
        if s.both_directions:
            direction = random_direction()
        else:
            direction = np.full(k, float(track.spec.start_direction))
        return start, direction

    def _lay_obstacles(self) -> None:
        """New obstacles, away from where the cars are now."""
        o = self.settings.obstacles
        count = round(o.per_10m * self.track.length / 10)
        cars = np.column_stack([self.state.x, self.state.y])
        if o.crossing:
            self.people = lay_people(self.track, count, o, self.rng, cars)
            self.discs = where_people_are(self.people)
            self.disc_velocity = np.zeros((len(self.people), 2))
            return
        self.discs = lay_obstacles(self.track, count, o.radius, self.rng, cars, o.clear)
        self.disc_velocity = headings(o.speed, self.rng, len(self.discs))

    def exact_scan(self) -> Array:
        """Where the LiDAR beams really end right now, (cars, beams) metres. The drivers get an
        older reading with some error in it, `senses.scan`; this one is for drawing."""
        return self.senses.lidar.scan(self.track, self.state, discs=self.discs)

    # --- driving ---

    def step(self, actions: Array) -> Step:
        """Drive every car for one step. `actions` is (cars, 3): steering -1..1, throttle -1..1
        (negative brakes) and handbrake 0..1."""
        applied = self._take_actions(actions)
        self.slip_before = rear_slip_angle(self.state, self.params)
        crashed = self._drive(applied)
        jerk = rewards.jerk_term(applied, self.last_controls)
        self.last_controls = applied
        self.senses.feel(self.state, self.agent_dt)
        progress = self._update_progress()
        self.steps += 1
        self.agent_steps += 1
        self._renew_obstacles()

        end = self._why_ended(crashed)
        truncated = end == End.TIME
        terminated = (end != End.NONE) & ~truncated
        terms = self._score(end, progress, jerk)
        reward = rewards.combine(terms, self.car_weights)

        self.senses.frames.append(self._look(scanning=self.steps % self.senses.scan_every == 0))
        frame = self.senses.current(self.condition)
        final_obs = self.senses.with_history(frame)
        done = terminated | truncated
        steps, travelled = self.steps.copy(), self.travelled.copy()
        if done.any():
            self._start_drives(done)
            frame = self.senses.current(self.condition)
        return Step(
            obs=self._remember_frame(frame, done),
            reward=reward,
            terms=terms,
            terminated=terminated,
            truncated=truncated,
            final_obs=final_obs,
            end=end,
            episode_steps=steps,
            episode_progress=travelled,
        )

    def _take_actions(self, actions: Array) -> Array:
        """The actions that take effect now; a car may react a few steps late."""
        actions = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.n, 3), -1, 1)
        actions[:, 2] = np.maximum(actions[:, 2], 0)
        self._actions.append(actions)
        return delayed(self._actions, self.condition.action_delays)

    def _drive(self, applied: Array) -> np.ndarray:
        """Move the cars through one step's physics. Returns which ones hit something."""
        s = self.settings
        controls = Controls(*applied.T.copy())
        self.condition.spoil(controls, self.steps, self.state.vx)
        if s.obstacles.crossing:
            self._people_cross()
        else:
            walk(self.track, self.discs, self.disc_velocity, s.obstacles, self.agent_dt, self.rng)

        drift_physics = self.condition.drift_physics
        if len(self.patches) and self.car_drift.any():  # less grip on a slippery patch
            drift_physics = drift_physics.copy()
            slippery = grip_at(self.patches, self.state.x, self.state.y)
            slippery = np.where(self.condition.looked_after, 1.0, slippery)
            drift_physics[:, DRIFT["mu"]] *= slippery

        crashed = np.zeros(self.n, dtype=bool)
        for _ in range(s.substeps):
            self._move(controls, drift_physics)
            self.gap = clearance(self.track, self.outline, self.state, self.discs)
            hit = self.gap <= 0
            if hit.any():  # a crashed car stops where it hit
                st = self.state
                st.vx[hit] = st.vy[hit] = st.yaw_rate[hit] = 0.0
                crashed |= hit
        return crashed

    def _people_cross(self) -> None:
        if not len(self.people):
            return
        st, before = self.state, self.discs
        coming = car_coming(
            self.people[:, None],
            self.s,
            self.direction,
            st.vx,
            self.track.length,
            self.settings.obstacles.look_ahead,
        ).any(axis=1)
        nearest = np.hypot(before[:, :1] - st.x, before[:, 1:2] - st.y).argmin(axis=1)
        cars = (st.x[nearest], st.y[nearest])
        self.people = cross(self.people, coming, cars, self.agent_dt)
        self.discs = where_people_are(self.people)
        self.disc_velocity = (self.discs[:, :2] - before[:, :2]) / self.agent_dt

    def _move(self, controls: Controls, drift_physics: Array) -> None:
        """One small step of the physics. Cars that can slide use the drift model, the others
        the simpler one where tyres always grip."""
        drifting, grip_physics = self.car_drift, self.condition.grip_physics
        if drifting.all():
            step_drift(self.state, controls, drift_physics, self.dt)
        elif not drifting.any():
            step_grip(self.state, controls, grip_physics, self.dt)
        else:
            for cars, step, physics in (
                (drifting, step_drift, drift_physics),
                (~drifting, step_grip, grip_physics),
            ):
                part = self.state.subset(cars)
                step(part, controls.subset(cars), physics[cars], self.dt)
                self.state.assign(cars, part)

    def _update_progress(self) -> Array:
        """Metres each car gained along the track, and how long it has been getting nowhere."""
        segment, along, lateral = self.track.project_many(self.state.x, self.state.y, self.segment)
        progress = np.asarray(self.track.progress_delta(self.s, along) * self.direction)
        self.segment, self.s, self.lateral = segment, along, lateral
        self.travelled += progress
        moving_on = self.travelled >= self.best + self.settings.stall_progress
        self.best = np.where(moving_on, self.travelled, self.best)
        self.stall_time = np.where(moving_on, 0.0, self.stall_time + self.agent_dt)
        return progress

    def _renew_obstacles(self) -> None:
        o = self.settings.obstacles
        every = max(1, round(o.every_seconds / self.agent_dt))
        if o.per_10m > 0 and not o.crossing and self.agent_steps % every == 0:
            self._lay_obstacles()

    def _why_ended(self, crashed: np.ndarray) -> np.ndarray:
        """An `End` for every car. The later lines win when several apply."""
        s, st = self.settings, self.state
        sideways = np.abs(np.arctan2(st.vy, np.abs(st.vx) + 1e-9))
        spun = (sideways > math.radians(s.drift_reward.spin_deg)) & (st.vx > s.blend_speed)

        end = np.full(self.n, End.NONE, dtype=np.int64)
        end[self.steps >= s.max_steps] = End.TIME
        if not self.track.closed:
            left = np.where(self.direction > 0, self.track.length - self.s, self.s)
            end[left <= self.params.length] = End.FINISHED
        end[self.stall_time >= s.stall_seconds] = End.STALL
        end[spun] = End.SPIN
        end[crashed] = End.CRASH
        return end

    def _score(self, end: np.ndarray, progress: Array, jerk: Array) -> Array:
        """The reward terms, (cars, len(rewards.TERMS)). Weights are applied afterwards."""
        s, st, p = self.settings, self.state, self.params
        terms = np.zeros((self.n, len(rewards.TERMS)))
        terms[:, rewards.PROGRESS] = progress
        terms[:, rewards.SPEED] = st.vx / p.max_speed
        terms[:, rewards.TIME] = 1.0
        terms[:, rewards.CRASH] = np.isin(end, (End.CRASH, End.SPIN, End.STALL))
        terms[:, rewards.DRIFT] = rewards.drift_term(
            rear_slip_angle(st, p),
            st.vx,
            progress,
            self.car_drift,
            s.blend_speed,
            self.agent_dt,
            s.drift_reward,
            self._corners(),
            (rear_slip_angle(st, p) - self.slip_before) / self.agent_dt,
        )
        terms[:, rewards.WALL] = rewards.wall_term(self.gap, st.vx, s.room, self.agent_dt)
        terms[:, rewards.JERK] = jerk
        terms[:, rewards.G_FORCE] = rewards.g_force_term(self.senses.accel, self.agent_dt)
        return terms

    def _corners(self) -> Array:
        """How much of a left and of a right corner each car is in, the way it drives."""
        bends = self.track.bends[self.segment]
        return np.where(self.direction[:, None] > 0, bends, bends[:, ::-1])

    def _look(self, scanning: np.ndarray) -> np.ndarray:
        return self.senses.look(
            self.track,
            self.state,
            self.discs,
            self.condition,
            self.rng,
            scanning,
            self.steps,
            self.last_controls,
            (self.segment, self.lateral, self.direction),
        )

    def _remember_frame(self, frame: np.ndarray, done: np.ndarray) -> np.ndarray:
        """The observation: the frame and the ones before it. A car that starts over remembers
        only standing at its start."""
        obs = self.senses.with_history(frame)
        past = self.senses.past
        if past.maxlen:
            past.append(frame.copy())
            for earlier in past:
                earlier[done] = frame[done]
            obs[done] = np.tile(frame[done], 1 + self.settings.history)
        return obs
