"""Training the driver's memory (drivers/memory.py): an LSTM that learns to guess what has
changed about the car from stretches of driving, where the simulator knows the answers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from sdc.drivers.memory import FEEL_SCALE, GUESSES, MemorySettings
from sdc.simulator.car_condition import BRAKE_FAILURE, PULL, SENSITIVITY

Weights = dict[str, jax.Array]


def init(key: jax.Array, inputs: int, units: int) -> Weights:
    k = jax.random.split(key, 3)
    glorot = jax.nn.initializers.glorot_uniform()
    b = jnp.zeros(4 * units).at[units : 2 * units].set(1.0)  # start by keeping what it holds
    return {
        "wx": glorot(k[0], (inputs, 4 * units)),
        "wh": glorot(k[1], (units, 4 * units)),
        "b": b,
        "guess_w": glorot(k[2], (units, len(GUESSES))),
        "guess_b": jnp.zeros(len(GUESSES)),
    }


def step(p: Weights, h: jax.Array, c: jax.Array, felt: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`drivers.memory.lstm_step`."""
    z = (felt * FEEL_SCALE) @ p["wx"] + h @ p["wh"] + p["b"]
    keep_new, keep_old, new, show = jnp.split(z, 4, axis=-1)
    c = jax.nn.sigmoid(keep_old) * c + jax.nn.sigmoid(keep_new) * jnp.tanh(new)
    return jax.nn.sigmoid(show) * jnp.tanh(c), c


def guess(p: Weights, h: jax.Array) -> jax.Array:
    return h @ p["guess_w"] + p["guess_b"]


def guess_along(p: Weights, felt: jax.Array, first: jax.Array) -> jax.Array:
    """Guesses after every step of the stretches `felt` (stretches, steps, inputs). `first`
    marks steps that start a new drive, where the memory starts empty."""

    def one(memory: tuple[jax.Array, jax.Array], now: tuple[jax.Array, jax.Array]) -> Any:
        felt_now, first_now = now
        h, c = (jnp.where(first_now[:, None], 0.0, m) for m in memory)
        h, c = step(p, h, c, felt_now)
        return (h, c), h

    empty = jnp.zeros((len(felt), p["wh"].shape[0]))
    _, hs = jax.lax.scan(one, (empty, empty), (felt.swapaxes(0, 1), first.swapaxes(0, 1)))
    return guess(p, hs.swapaxes(0, 1))


def answers(cars: Any) -> jax.Array:
    """What the memory should guess for each car right now, (cars, len(GUESSES))."""
    on = cars.steps[:, None] >= cars.disturb_at
    return jnp.stack(
        [
            cars.grip - 1,
            jnp.where(on[:, PULL], cars.pull, 0.0),
            jnp.where(on[:, BRAKE_FAILURE], 1 - cars.brake_kept, 0.0),
            jnp.where(on[:, SENSITIVITY], cars.gain[:, 0] - 1, 0.0),
            jnp.where(on[:, SENSITIVITY], cars.gain[:, 1] - 1, 0.0),
        ],
        axis=1,
    ).astype(jnp.float32)


class MemoryLearner:
    def __init__(self, settings: MemorySettings, feels: slice) -> None:
        self.s = settings
        self.feels = feels
        self.opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(settings.learning_rate))

    def init(self, key: jax.Array) -> tuple[Weights, Any]:
        p = init(key, self.feels.stop - self.feels.start, self.s.units)
        return p, self.opt.init(p)

    def rows(self, key: jax.Array, cars: int, start: jax.Array, held: jax.Array, size: int) -> Any:
        """Replay rows of random stretches, (stretches, steps). The replay holds one step of
        every car at a time, so a car's next step is `cars` rows on. `start` is the oldest
        step held, `held` how many there are and `size` how many fit."""
        k1, k2 = jax.random.split(key)
        n = self.s.stretches
        begin = start + jax.random.randint(k1, (n,), 0, held - self.s.sequence + 1)
        car = jax.random.randint(k2, (n,), 0, cars)
        return (begin[:, None] + jnp.arange(self.s.sequence)) % size * cars + car[:, None]

    def update(
        self, p: Weights, opt: Any, obs: jax.Array, first: jax.Array, right: jax.Array
    ) -> tuple[Weights, Any, jax.Array]:
        """One step towards the `right` answers. Also returns the mean squared error."""

        def error(p: Weights) -> jax.Array:
            wrong = guess_along(p, obs[..., self.feels], first) - right
            return jnp.mean(wrong[:, self.s.burn_in :] ** 2)

        loss, grads = jax.value_and_grad(error)(p)
        change, opt = self.opt.update(grads, opt, p)
        return optax.apply_updates(p, change), opt, loss

    def for_the_app(self, p: Weights) -> dict[str, np.ndarray]:
        """What `Remembering` loads (best.memory.npz)."""
        feels = np.array([self.feels.start, self.feels.stop])
        return {"feels": feels, **{k: np.asarray(v, np.float32) for k, v in p.items()}}
