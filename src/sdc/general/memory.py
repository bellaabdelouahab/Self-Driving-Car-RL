"""A memory for any task: an LSTM that learns by guessing what it will sense next. It is never
told what to look for. Each number it guesses gets its own learned noise, so the ones nobody can
predict don't drown the ones that say something."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax

from sdc.drivers.memory import FEEL_SCALE
from sdc.gpu import memory as lstm

HEAD = 256  # units between the memory and its guess


class Memory:
    def __init__(self, inputs: int, actions: int, units: int) -> None:
        self.inputs, self.actions, self.units = inputs, actions, units
        self.opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))

    def start(self, key: jax.Array, copies: int) -> dict[str, Any]:
        k1, k2 = jax.random.split(key)
        seen = self.inputs - self.actions
        glorot = jax.nn.initializers.glorot_uniform()
        p = {
            **lstm.init(k1, self.inputs, self.units),
            # from the memory, what it senses and what it does now
            "in_w": glorot(k2, (self.units + self.inputs + self.actions, HEAD)),
            "in_b": jnp.zeros(HEAD),
            "out_w": jnp.zeros((HEAD, seen)),
            "out_b": jnp.zeros(seen),
            "noise": jnp.zeros(seen),  # log of the squared error to expect of each number
        }
        del p["guess_w"], p["guess_b"]
        begun = {**self.empty(copies), "first": jnp.ones(copies, bool)}
        return {**begun, "lstm": p, "lstm_opt": self.opt.init(p)}

    def empty(self, copies: int) -> dict[str, jax.Array]:
        return {"h": jnp.zeros((copies, self.units)), "c": jnp.zeros((copies, self.units))}

    def rows(self, shape: tuple[int, int]) -> dict[str, jax.Array]:
        """What the replay keeps of it: the memory before each step, in half precision."""
        size = (*shape, self.units)
        return {
            "h": jnp.zeros(size, jnp.float16),
            "c": jnp.zeros(size, jnp.float16),
            "first": jnp.zeros(shape, bool),
        }

    def before(self, c: dict[str, Any]) -> dict[str, jax.Array]:
        return {k: c[k] for k in ("h", "c", "first")}

    def watch(self, p: Any, c: dict[str, Any], x: jax.Array) -> dict[str, jax.Array]:
        h, cell = lstm.step(p, c["h"], c["c"], x / FEEL_SCALE)
        return {"h": h, "c": cell}

    def forget(self, c: dict[str, Any], over: jax.Array) -> dict[str, jax.Array]:
        """Empty for the copies that start over."""
        kept = {k: jnp.where(over[:, None], 0.0, c[k]) for k in ("h", "c")}
        return {**kept, "first": over}

    def learn(
        self, now: Any, held: Any, x: jax.Array, x_next: jax.Array, first: jax.Array, lead_in: int
    ) -> tuple[Any, jax.Array, jax.Array]:
        """One update from stretches (stretches, steps, numbers) that begin with `held` in the
        memory. Also returns the memory after each step, and after the one that follows it."""
        p, opt = now
        held = tuple(a.astype(jnp.float32) for a in held)

        def remember(p: Any) -> tuple[jax.Array, jax.Array]:
            def one(m: Any, step: Any) -> tuple[Any, Any]:
                x, first = step
                h, c = (jnp.where(first[:, None], 0.0, v) for v in m)
                m = lstm.step(p, h, c, x / FEEL_SCALE)
                return m, m

            _, (h, c) = jax.lax.scan(one, held, (x.swapaxes(0, 1), first.swapaxes(0, 1)))
            return h.swapaxes(0, 1), c.swapaxes(0, 1)

        def wrong(p: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            h, c = remember(p)
            seen = self.inputs - self.actions
            now = jnp.concatenate(
                [h, x, x_next[..., seen:]], axis=-1
            )  # its last action is this one
            guess = jax.nn.relu(now @ p["in_w"] + p["in_b"]) @ p["out_w"] + p["out_b"]
            error = (guess - (x_next - x)[..., :seen])[:, lead_in:] ** 2
            noise = jnp.clip(p["noise"], -12, 4)
            return jnp.mean(jnp.exp(-noise) * error + noise), (h, c)

        (_, (h, c)), grads = jax.value_and_grad(wrong, has_aux=True)(p)
        change, opt = self.opt.update(grads, opt, p)
        h_next, _ = lstm.step(p, h, c, x_next / FEEL_SCALE)
        h, h_next = jax.lax.stop_gradient((h, h_next))
        return (optax.apply_updates(p, change), opt), h, h_next
