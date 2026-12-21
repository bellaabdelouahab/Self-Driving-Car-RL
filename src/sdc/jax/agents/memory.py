"""agents/memory.py in JAX: the LSTM, its belief and the guess head, as pure functions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from sdc.agents.memory import TRUTHS

Memory = dict[str, jax.Array]


def init_memory(key: jax.Array, inputs: int, units: int, belief: int) -> Memory:
    """Glorot-uniform kernels; the forget gate's bias at 1, so it starts out remembering.
    The belief starts at 0 (zero kernel), so a new driver starts as one without memory."""

    def glorot(k: jax.Array, a: int, b: int) -> jax.Array:
        limit = np.sqrt(6 / (a + b))
        return jax.random.uniform(k, (a, b), minval=-limit, maxval=limit)

    k = jax.random.split(key, 3)
    b = jnp.zeros(4 * units).at[units : 2 * units].set(1.0)
    return {
        "wx": glorot(k[0], inputs, 4 * units),
        "wh": glorot(k[1], units, 4 * units),
        "b": b,
        "belief_w": jnp.zeros((units, belief)),
        "belief_b": jnp.zeros(belief),
        "guess_w": glorot(k[2], units, len(TRUTHS)),
        "guess_b": jnp.zeros(len(TRUTHS)),
    }


def step(p: Memory, h: jax.Array, c: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`agents.memory.lstm_step`."""
    z = x @ p["wx"] + h @ p["wh"] + p["b"]
    i, f, g, o = jnp.split(z, 4, axis=-1)
    c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
    return jax.nn.sigmoid(o) * jnp.tanh(c), c


def belief(p: Memory, h: jax.Array) -> jax.Array:
    return jnp.tanh(h @ p["belief_w"] + p["belief_b"])


def guess(p: Memory, h: jax.Array) -> jax.Array:
    return h @ p["guess_w"] + p["guess_b"]


def unroll(p: Memory, x: jax.Array, first: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Run the memory along stretches `x` (B, L, inputs) from an empty one, emptying it again
    where `first` (B, L) marks an episode's first step. The hidden and cell states after each
    step, (B, L, units) each."""
    units = p["wh"].shape[0]
    zero = jnp.zeros((x.shape[0], units), x.dtype)

    def one(carry: tuple[jax.Array, jax.Array], xs: tuple[jax.Array, jax.Array]):
        h, c = carry
        x_t, first_t = xs
        h = jnp.where(first_t[:, None], 0.0, h)
        c = jnp.where(first_t[:, None], 0.0, c)
        h, c = step(p, h, c, x_t)
        return (h, c), (h, c)

    _, (hs, cs) = jax.lax.scan(one, (zero, zero), (x.swapaxes(0, 1), first.swapaxes(0, 1)))
    return hs.swapaxes(0, 1), cs.swapaxes(0, 1)


def numpy_params(p: Memory) -> dict[str, np.ndarray]:
    """What the app's `Remembering` loads (best.memory.npz)."""
    return {k: np.asarray(v, np.float32) for k, v in p.items()}
