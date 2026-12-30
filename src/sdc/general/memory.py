"""A model of the world for any task: an LSTM remembers what happened, and learns by guessing what
its next few actions will lead to: what it senses, the reward, and whether the try ends there. It is
never told what to look for. Each number it guesses gets its own learned noise, so the ones nobody
can predict don't drown the ones that say something."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax

from sdc.drivers.memory import FEEL_SCALE
from sdc.gpu import memory as lstm

RATE = 1e-3  # how fast it learns


class Memory:
    def __init__(
        self,
        inputs: int,
        actions: int,
        units: int,
        ahead: int = 1,
        last_rate: float = 1.0,
        lessons: int = 0,
        own_ahead: bool = False,
    ) -> None:
        """`ahead` is how many steps into the future it guesses. Over that many `lessons`, its
        learning rate falls to the share `last_rate`. With `own_ahead` it finds out by itself how
        far to look, up to `ahead`."""
        self.own_ahead = own_ahead
        self.inputs, self.actions, self.units, self.ahead = inputs, actions, units, ahead
        rate: float | optax.Schedule = RATE
        if lessons:
            rate = optax.cosine_decay_schedule(RATE, lessons, alpha=last_rate)
        self.opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))

    def start(self, key: jax.Array, copies: int) -> dict[str, Any]:
        k1, k2, k3 = jax.random.split(key, 3)
        guesses = self.inputs - self.actions + 2  # its senses, the reward and the end
        glorot, units = jax.nn.initializers.glorot_uniform(), self.units
        p = {
            **lstm.init(k1, self.inputs, units),
            # from the memory and what it senses now, to where it imagines it is
            "now_w": glorot(k2, (units + self.inputs, units)),
            "now_b": jnp.zeros(units),
            # one imagined step, from there and the action
            "step_w": glorot(k3, (units + self.actions, units)),
            "step_b": jnp.zeros(units),
            "out_w": jnp.zeros((units, guesses)),
            "out_b": jnp.zeros(guesses),
            # log of the squared error to expect of each number, for each step ahead
            "noise": jnp.zeros((self.ahead, guesses)),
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

    def imagine(self, p: Any, h: jax.Array, x: jax.Array, actions: jax.Array) -> jax.Array:
        """Its guesses (steps, ..., numbers) for the `actions` (steps, ..., controls) from here."""

        def one(at: jax.Array, action: jax.Array) -> tuple[jax.Array, jax.Array]:
            change = jnp.concatenate([at, action], axis=-1) @ p["step_w"] + p["step_b"]
            at = at + jax.nn.relu(change)
            at = at / jnp.sqrt((at**2).mean(-1, keepdims=True) + 1e-6)
            return at, at @ p["out_w"] + p["out_b"]

        begin = jax.nn.relu(jnp.concatenate([h, x], axis=-1) @ p["now_w"] + p["now_b"])
        return jax.lax.scan(one, begin, actions)[1]

    def trust(self, off: jax.Array, happened: jax.Array, counts: jax.Array) -> jax.Array:
        """How much each guess counts: (steps ahead, 1, 1, numbers). The next step always does. One
        further counts as much as the steps before it beat guessing the average every time."""

        def mean(a: jax.Array) -> jax.Array:
            return (counts * a).sum((1, 2), keepdims=True) / (counts.sum((1, 2), keepdims=True) + 1)

        spread = mean((happened - mean(happened)) ** 2)
        skill = jnp.clip(1 - mean(off) / (spread + 1e-8), 0.0, 1.0)
        return jnp.cumprod(skill.at[1:].set(skill[:-1]).at[0].set(1.0), axis=0)

    def learn(self, now: Any, held: Any, r: dict[str, jax.Array], lead_in: int) -> tuple[Any, ...]:
        """One update from stretches (stretches, steps, numbers) of `x`, `x_next`, `action`,
        `reward`, `failed` and `first`, that begin with `held` in the memory. Also returns the
        memory after each step, and after the one that follows it."""
        p, opt = now
        held = tuple(a.astype(jnp.float32) for a in held)
        x, x_next, first = r["x"], r["x_next"], r["first"]
        seen, length = self.inputs - self.actions, x.shape[1]
        # for every step to guess from, the ones that follow: (steps ahead, stretches, steps, ...)
        begin = jnp.arange(lead_in, length)
        then = begin + jnp.arange(self.ahead)[:, None]
        known = (then < length)[:, None, :, None]
        then = jnp.minimum(then, length - 1)

        def ahead(a: jax.Array) -> jax.Array:
            return a[:, then].swapaxes(0, 1)

        happened = jnp.concatenate(
            [ahead(x_next)[..., :seen] - x[:, begin, :seen]]
            + [ahead(r[k])[..., None] for k in ("reward", "failed")],
            axis=-1,
        )
        # what comes after the end of a try has nothing to do with it
        same_try = jnp.cumprod(1.0 - ahead(first).at[0].set(False), axis=0)[..., None] * known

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
            guess = self.imagine(p, h[:, begin], x[:, begin], ahead(r["action"]))
            noise = jnp.clip(p["noise"], -12, 4)[:, None, None]
            off = (guess - happened) ** 2
            count = same_try
            if self.own_ahead:
                count = same_try * jax.lax.stop_gradient(self.trust(off, happened, same_try))
            count = jnp.broadcast_to(count, off.shape)
            error = jnp.exp(-noise) * off + noise
            return (count * error).sum() / count.sum(), (h, c)

        (_, (h, c)), grads = jax.value_and_grad(wrong, has_aux=True)(p)
        change, opt = self.opt.update(grads, opt, p)
        h_next, _ = lstm.step(p, h, c, x_next / FEEL_SCALE)
        h, h_next = jax.lax.stop_gradient((h, h_next))
        return (optax.apply_updates(p, change), opt), h, h_next
