"""Tasks for the general learner. None of them share anything but the shape of `Task`."""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp


class Happened(NamedTuple):
    """One step of every copy of a task."""

    obs: jax.Array  # what it senses now; after the end of a try, the start of the next
    last_obs: jax.Array  # what it sensed at the end of the step, before starting over
    reward: jax.Array
    failed: jax.Array  # the try ended there, nothing more to win
    out_of_time: jax.Array  # it was only cut short


class Task(Protocol):
    copies: int  # played side by side
    senses: int  # numbers it senses
    actions: int  # numbers it chooses, each -1..1
    max_steps: int  # of one try

    def reset(self, key: jax.Array) -> tuple[Any, jax.Array]: ...

    def spread(self, state: Any, key: jax.Array) -> Any:
        """The same starts, with every copy at a random point of its time."""
        ...

    def step(self, state: Any, action: jax.Array, key: jax.Array) -> tuple[Any, Happened]: ...


class Simple:
    """A task written for one copy: `begin`, `look` and `move`. Runs many and starts them over."""

    senses = actions = max_steps = 0

    def __init__(self, copies: int) -> None:
        self.copies = copies

    def begin(self, key: jax.Array) -> Any:
        raise NotImplementedError

    def look(self, s: Any) -> jax.Array:
        raise NotImplementedError

    def move(self, s: Any, action: jax.Array) -> tuple[Any, jax.Array, jax.Array]:
        """The next state, the reward, and whether it failed."""
        raise NotImplementedError

    def reset(self, key: jax.Array) -> tuple[Any, jax.Array]:
        s = jax.vmap(self.begin)(jax.random.split(key, self.copies))
        return (s, jnp.zeros(self.copies, jnp.int32)), jax.vmap(self.look)(s)

    def spread(self, state: Any, key: jax.Array) -> Any:
        return state[0], jax.random.randint(key, (self.copies,), 0, self.max_steps)

    def step(self, state: Any, action: jax.Array, key: jax.Array) -> tuple[Any, Happened]:
        s, age = state
        s, reward, failed = jax.vmap(self.move)(s, jnp.clip(action, -1, 1))
        last_obs, age = jax.vmap(self.look)(s), age + 1
        late = (age >= self.max_steps) & ~failed
        over = failed | late
        fresh = jax.vmap(self.begin)(jax.random.split(key, self.copies))

        def pick(new: jax.Array, old: jax.Array) -> jax.Array:
            return jnp.where(over.reshape(-1, *[1] * (old.ndim - 1)), new, old)

        s = jax.tree.map(pick, fresh, s)
        age = jnp.where(over, 0, age)
        return (s, age), Happened(jax.vmap(self.look)(s), last_obs, reward, failed, late)


class Pendulum(Simple):
    """Swing a pole up and keep it there. The motor is too weak to lift it in one go."""

    senses, actions, max_steps = 3, 1, 200

    def begin(self, key: jax.Array) -> Any:
        angle, speed = jax.random.uniform(key, (2,), minval=-1.0, maxval=1.0)
        return angle * math.pi, speed

    def look(self, s: Any) -> jax.Array:
        return jnp.array([jnp.cos(s[0]), jnp.sin(s[0]), s[1]])

    def move(self, s: Any, action: jax.Array) -> tuple[Any, jax.Array, jax.Array]:
        angle, speed = s
        push = 2 * action[0]
        off = (angle + math.pi) % (2 * math.pi) - math.pi  # 0 = upright
        reward = -(off**2 + 0.1 * speed**2 + 0.001 * push**2)
        speed = jnp.clip(speed + (15 * jnp.sin(angle) + 3 * push) * 0.05, -8, 8)
        return (angle + speed * 0.05, speed), reward, jnp.array(False)


class BlindPendulum(Pendulum):
    """The same, but it can't sense how fast the pole turns: it has to remember."""

    senses = 2

    def look(self, s: Any) -> jax.Array:
        return super().look(s)[:2]


class Drone(Simple):
    """A drone seen from the side, with two rotors, flies to a target in a wind it can't sense.
    Hitting the edge of the room or turning over ends the try."""

    senses, actions, max_steps = 7, 2, 200

    def begin(self, key: jax.Array) -> Any:
        k1, k2, k3 = jax.random.split(key, 3)
        where, target = jax.random.uniform(k1, (2, 2), minval=-1.5, maxval=1.5)
        wind = jax.random.uniform(k2, (2,), minval=-3.0, maxval=3.0)
        tilt = jax.random.uniform(k3, (), minval=-0.3, maxval=0.3)
        return where, jnp.zeros(2), tilt, jnp.zeros(()), target, wind

    def look(self, s: Any) -> jax.Array:
        where, speed, tilt, turning, target, _ = s
        return jnp.concatenate(
            [target - where, speed, jnp.array([jnp.sin(tilt), turning]), where[:1]]
        )

    def move(self, s: Any, action: jax.Array) -> tuple[Any, jax.Array, jax.Array]:
        where, speed, tilt, turning, target, wind = s
        dt, left, right = 0.05, 9.81 * (1 + action[0]) / 2 * 1.0, 9.81 * (1 + action[1]) / 2 * 1.0
        up = 2 * (left + right) / 2
        pull = jnp.array([-jnp.sin(tilt) * up, jnp.cos(tilt) * up - 9.81 / 2]) + wind * jnp.array(
            [1, 0.3]
        )
        speed = speed + (pull - 0.3 * speed) * dt
        turning = turning + ((right - left) * 1.5 - 0.5 * turning) * dt
        where, tilt = where + speed * dt, tilt + turning * dt
        away = jnp.linalg.norm(target - where)
        failed = (jnp.abs(where).max() > 3) | (jnp.abs(tilt) > math.pi / 2)
        reward = jnp.exp(-2 * away) - 10.0 * failed
        return (where, speed, tilt, turning, target, wind), reward, failed


class Ice(Simple):
    """A small car on a winding road, with a grip it can't sense. Leaving the road ends the try.
    What makes the big simulator hard, in a task that trains in minutes on a laptop."""

    senses, actions, max_steps = 10, 2, 300
    half_width, top_speed = 4.0, 25.0
    looks_at = jnp.array([0.0, 6.0, 14.0, 26.0, 42.0])  # metres ahead

    def begin(self, key: jax.Array) -> Any:
        k1, k2, k3 = jax.random.split(key, 3)
        phases = jax.random.uniform(k1, (3,), maxval=2 * math.pi)
        grip = jax.random.uniform(k2, (), minval=0.25, maxval=1.0)
        speed = jax.random.uniform(k3, (), minval=3.0, maxval=10.0)
        zero = jnp.zeros(())
        return zero, zero, zero, speed, zero, phases, grip  # along, across, heading, speeds

    def bend(self, phases: jax.Array, along: jax.Array) -> jax.Array:
        lengths = jnp.array([110.0, 61.0, 37.0])
        waves = jnp.sin(2 * math.pi * along[..., None] / lengths + phases)
        return (waves * jnp.array([0.02, 0.025, 0.015])).sum(-1)

    def look(self, s: Any) -> jax.Array:
        along, across, heading, speed, slide, phases, _ = s
        car = jnp.array([across, jnp.sin(heading), jnp.cos(heading), speed, slide])
        return jnp.concatenate([car, self.bend(phases, along + self.looks_at)])

    def move(self, s: Any, action: jax.Array) -> tuple[Any, jax.Array, jax.Array]:
        along, across, heading, speed, slide, phases, grip = s
        dt, most = 0.05, 9.81 * grip
        turn = action[0] * jnp.minimum(speed / 6, 2.0)
        push = jnp.clip(jnp.where(action[1] > 0, 5.0, 9.0) * action[1], -most, most)
        # the tyres stop the car from sliding, with the grip that gas and brake leave them
        side = jnp.sqrt(jnp.maximum(most**2 - push**2, 0.0))
        hold = jnp.clip(turn * speed - slide / dt, -side, side)
        new_speed = jnp.clip(speed + (push + turn * slide) * dt, 0.0, self.top_speed)
        slide = slide + (hold - turn * speed) * dt
        speed = new_speed
        bend = self.bend(phases, along)
        onward = (speed * jnp.cos(heading) - slide * jnp.sin(heading)) / (1 - across * bend)
        across = across + (speed * jnp.sin(heading) + slide * jnp.cos(heading)) * dt
        heading = heading + (turn - bend * onward) * dt
        failed = (jnp.abs(across) > self.half_width) | (jnp.cos(heading) < 0)
        reward = onward * dt / 10 - 2.0 * failed
        state = along + onward * dt, across, heading, speed, slide, phases, grip
        return state, reward, failed


class Cars:
    """This project's car as a task: `GpuEnv` with its points added up. With `told`, it also senses
    its real grip and faults, only to measure what knowing them is worth."""

    actions = 3

    def __init__(self, env: Any, told: bool = False) -> None:
        from sdc.drivers.memory import GUESSES
        from sdc.simulator import rewards

        self.env, self.copies, self.told = env, env.n, told
        self.senses = env.obs_size + (len(GUESSES) if told else 0)
        self.max_steps = env.settings.max_steps
        weights = env.settings.rewards.vector() * rewards.SIGNS
        self.weights = jnp.asarray(weights / abs(weights).sum(), jnp.float32)

    def reset(self, key: jax.Array) -> tuple[Any, jax.Array]:
        state, obs = self.env.reset(key)
        return state, self._sense(state, obs)

    def _sense(self, state: Any, obs: jax.Array) -> jax.Array:
        from sdc.gpu.memory import answers

        return jnp.concatenate([obs, answers(state)], axis=1) if self.told else obs

    def spread(self, state: Any, key: jax.Array) -> Any:
        return state._replace(steps=jax.random.randint(key, (self.copies,), 0, self.max_steps))

    def step(self, state: Any, action: jax.Array, key: jax.Array) -> tuple[Any, Happened]:
        cars, out = self.env.step(state, action, key)
        reward = out.terms @ self.weights
        # `final_obs` still has the scan from before, so it is only for drives that ended
        over = out.terminated | out.truncated
        obs = self._sense(cars, out.obs)
        last = jnp.where(over[:, None], self._sense(state, out.final_obs), obs)
        return cars, Happened(obs, last, reward, out.terminated, out.truncated)
