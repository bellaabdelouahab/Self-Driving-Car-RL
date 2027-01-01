"""SAC (drivers/sac.py) in JAX: the same networks, losses and update order, as pure functions
the trainer compiles together with the simulator."""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from sdc.drivers.sac import CONTROLS, LOG_STD_MAX, LOG_STD_MIN, SACSettings

Params = list[dict[str, jax.Array]]  # one dict per layer: a Dense, then its LayerNorm
MOST = 5.0  # the largest return a critic with atoms can predict
LN_EPSILON = 1e-3  # Keras's LayerNormalization default, so exported actors drive the same


def init_mlp(key: jax.Array, inputs: int, outputs: int, hidden: tuple[int, ...]) -> Params:
    """Keras's defaults: Glorot-uniform kernels, zero biases, unit LayerNorm."""
    layers: Params = []
    sizes = (inputs, *hidden, outputs)
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        key, k = jax.random.split(key)
        limit = np.sqrt(6 / (a + b))
        layers.append(
            {"kernel": jax.random.uniform(k, (a, b), minval=-limit, maxval=limit),
             "bias": jnp.zeros(b)}
        )  # fmt: skip
        if i < len(hidden):
            layers.append({"gamma": jnp.ones(b), "beta": jnp.zeros(b)})
    return layers


def mlp(params: Params, x: jax.Array) -> jax.Array:
    for layer in params:
        if "kernel" in layer:
            x = x @ layer["kernel"] + layer["bias"]
        else:
            mean = x.mean(-1, keepdims=True)
            var = ((x - mean) ** 2).mean(-1, keepdims=True)
            x = (x - mean) / jnp.sqrt(var + LN_EPSILON) * layer["gamma"] + layer["beta"]
            x = jax.nn.relu(x)
    return x


def unit_weights(params: Params) -> Params:
    """The same net with its hidden weights back at a fixed size. A LayerNorm hides their size, so
    they would only grow, and every step would then change them less (arxiv.org/abs/2407.01800)."""
    out = []
    for layer in params[:-1]:
        if "kernel" in layer:
            size = jnp.linalg.norm(layer["kernel"], axis=0, keepdims=True)
            out.append({**layer, "kernel": layer["kernel"] / (size + 1e-8)})
        else:
            size = jnp.sqrt((layer["gamma"] ** 2 + layer["beta"] ** 2).mean())
            out.append({k: v / (size + 1e-8) for k, v in layer.items()})
    return [*out, params[-1]]


def share_out(values: jax.Array, chances: jax.Array, atoms: jax.Array) -> jax.Array:
    """The chances (rows, K) of `values` (rows, K), moved to the evenly spaced `atoms` (K,): each
    goes to the two around it, so the mean stays the same."""
    gap = atoms[1] - atoms[0]
    at = (jnp.clip(values, atoms[0], atoms[-1]) - atoms[0]) / gap
    near = jnp.clip(1 - jnp.abs(at[:, :, None] - jnp.arange(len(atoms))), 0.0, 1.0)
    return jnp.einsum("nk,nkj->nj", chances, near)


def keras_weights(params: Params) -> list[np.ndarray]:
    """The actor's weights in `drivers.networks.mlp`'s order, for `actor.set_weights`."""
    out = []
    for layer in params:
        keys = ("kernel", "bias") if "kernel" in layer else ("gamma", "beta")
        out += [np.asarray(layer[k], np.float32) for k in keys]
    return out


def from_keras(weights: list[np.ndarray], like: Params) -> Params:
    """Keras weights in `drivers.networks.mlp`'s order (`net.get_weights()`) as params shaped like
    `like`, the inverse of `keras_weights`."""
    out: Params = []
    flat = iter(weights)
    for layer in like:
        keys = ("kernel", "bias") if "kernel" in layer else ("gamma", "beta")
        out.append({k: jnp.asarray(next(flat), jnp.float32) for k in keys})
    if next(flat, None) is not None:
        raise ValueError("more Keras weights than layers")
    for new, old in zip(out, like, strict=True):
        for k, v in new.items():
            if v.shape != old[k].shape:
                raise ValueError(f"weights of shape {v.shape} don't fit {old[k].shape}")
    return out


class State(NamedTuple):
    actor: Params
    critics: tuple[Params, ...]
    targets: tuple[Params, ...]
    log_alpha: jax.Array
    actor_opt: Any
    critic_opt: Any
    alpha_opt: Any


class Batch(NamedTuple):
    x: jax.Array  # observation and context
    action: jax.Array
    reward: jax.Array  # scaled
    x_next: jax.Array
    done: jax.Array  # terminated, as float


class SAC:
    def __init__(
        self,
        inputs: int,
        settings: SACSettings,
        final_learning_rate: float | None = None,
        decay_updates: int = 0,
        average_critics: bool = False,
        beta2: float = 0.999,
        entropy_reward: bool = True,
        controls: int = CONTROLS,
        unit_weights: bool = False,
        atoms: int = 0,
        critics: int = 2,
    ) -> None:
        """With `final_learning_rate`, the rate falls on a cosine to it over `decay_updates`
        (each optimiser counts its own steps, so resuming carries on along the curve). With
        `atoms`, the critics give the chance of each of that many returns from -5 to 5.
        More than two `critics` work as two groups: each group averages its own."""
        self.s = settings
        self.inputs, self.controls = inputs, controls
        if critics < 2 or critics % 2:
            raise ValueError("critics must be an even number, 2 or more")
        self.critics = critics
        self.entropy_reward, self.unit_weights = entropy_reward, unit_weights
        self.average_critics = average_critics
        self.atoms = jnp.linspace(-MOST, MOST, atoms) if atoms else None
        clip = optax.clip_by_global_norm(settings.grad_clip)
        lr: float | optax.Schedule = settings.learning_rate
        if final_learning_rate is not None and decay_updates > 0:
            lr = optax.cosine_decay_schedule(
                settings.learning_rate,
                decay_updates,
                alpha=final_learning_rate / settings.learning_rate,
            )
        self.learning_rate = lr
        self.opt = optax.chain(clip, optax.adam(lr, b2=beta2))
        self.target_entropy = -float(controls)

    def init(self, key: jax.Array) -> State:
        s, k = self.s, jax.random.split(key, 1 + self.critics)
        actor = init_mlp(k[0], self.inputs, 2 * self.controls, s.hidden)
        outputs = 1 if self.atoms is None else len(self.atoms)
        sizes = self.inputs + self.controls, outputs, s.hidden
        critics = tuple(init_mlp(k[i], *sizes) for i in range(1, 1 + self.critics))
        if self.unit_weights:
            actor, critics = unit_weights(actor), tuple(unit_weights(c) for c in critics)
        log_alpha = jnp.log(jnp.asarray(s.initial_alpha))
        return State(
            actor, critics, jax.tree.map(jnp.copy, critics), log_alpha,
            self.opt.init(actor), self.opt.init(critics), self.opt.init(log_alpha),
        )  # fmt: skip

    def policy(self, actor: Params, x: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """A sampled squashed action and its log probability."""
        mean, log_std = jnp.split(mlp(actor, x), 2, axis=-1)
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        std = jnp.exp(log_std)
        u = mean + std * jax.random.normal(key, mean.shape)
        a = jnp.tanh(u)
        gauss = -0.5 * (((u - mean) / std) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi))
        return a, jnp.sum(gauss - jnp.log(1 - a**2 + 1e-6), axis=-1)

    @staticmethod
    def deterministic(actor: Params, x: jax.Array) -> jax.Array:
        return jnp.tanh(jnp.split(mlp(actor, x), 2, axis=-1)[0])

    def _q(self, critics: tuple[Params, ...], x: jax.Array, a: jax.Array) -> jax.Array:
        xa = jnp.concatenate([x, a], axis=-1)
        one, two = self._groups([self._value(c, xa) for c in critics])
        return (one + two) / 2 if self.average_critics else jnp.minimum(one, two)

    def _groups(self, guesses: list[jax.Array]) -> tuple[jax.Array, jax.Array]:
        """The average of each half of the critics."""
        half = self.critics // 2
        return sum(guesses[1:half], guesses[0]) / half, sum(
            guesses[half + 1 :], guesses[half]
        ) / half

    def _value(self, critic: Params, xa: jax.Array) -> jax.Array:
        out = mlp(critic, xa)
        return out[:, 0] if self.atoms is None else jax.nn.softmax(out) @ self.atoms

    def _chances_next(self, targets: tuple[Params, ...], xa: jax.Array) -> jax.Array:
        """What the target critics expect together: their mix, or the more careful group."""
        assert self.atoms is not None
        one, two = self._groups([jax.nn.softmax(mlp(t, xa)) for t in targets])
        if self.average_critics:
            return (one + two) / 2
        return jnp.where((one @ self.atoms <= two @ self.atoms)[:, None], one, two)

    def update(self, st: State, b: Batch, key: jax.Array) -> tuple[State, jax.Array]:
        """One gradient step, in drivers/sac.py's order: critics, actor, alpha, targets.
        Returns the new state and (loss, q, entropy)."""
        s, k1, k2 = self.s, *jax.random.split(key)
        alpha = jnp.exp(st.log_alpha)
        a_next, logp_next = self.policy(st.actor, b.x_next, k1)
        bonus = -alpha * logp_next if self.entropy_reward else jnp.zeros_like(logp_next)
        kept = s.gamma * (1.0 - b.done)
        if self.atoms is None:
            q_next = self._q(st.targets, b.x_next, a_next)
            y = jax.lax.stop_gradient(b.reward + kept * (q_next + bonus))
        else:
            chances = self._chances_next(st.targets, jnp.concatenate([b.x_next, a_next], axis=-1))
            returns = b.reward[:, None] + kept[:, None] * (self.atoms + bonus[:, None])
            y = jax.lax.stop_gradient(share_out(returns, chances, self.atoms))
        xa = jnp.concatenate([b.x, b.action], axis=-1)

        def critic_loss(critics: tuple[Params, ...]) -> tuple[jax.Array, jax.Array]:
            if self.atoms is not None:
                guesses = [mlp(c, xa) for c in critics]
                wrong = sum(-(y * jax.nn.log_softmax(g)).sum(-1).mean() for g in guesses)
                return jnp.asarray(wrong), jax.nn.softmax(guesses[0]) @ self.atoms
            q = [mlp(c, xa)[:, 0] for c in critics]
            return 0.5 * jnp.mean(sum(((one - y) ** 2 for one in q[1:]), (q[0] - y) ** 2)), q[0]

        (loss, q1), grads = jax.value_and_grad(critic_loss, has_aux=True)(st.critics)
        step, critic_opt = self.opt.update(grads, st.critic_opt, st.critics)
        critics = optax.apply_updates(st.critics, step)
        if self.unit_weights:
            critics = tuple(unit_weights(c) for c in critics)

        def actor_loss(actor: Params) -> tuple[jax.Array, jax.Array]:
            a_new, logp = self.policy(actor, b.x, k2)
            return jnp.mean(alpha * logp - self._q(critics, b.x, a_new)), logp

        (_, logp), grads = jax.value_and_grad(actor_loss, has_aux=True)(st.actor)
        step, actor_opt = self.opt.update(grads, st.actor_opt, st.actor)
        actor = optax.apply_updates(st.actor, step)
        if self.unit_weights:
            actor = unit_weights(actor)

        target = jax.lax.stop_gradient(logp + self.target_entropy)
        grad = jax.grad(lambda la: -jnp.mean(la * target))(st.log_alpha)
        step, alpha_opt = self.opt.update(grad, st.alpha_opt, st.log_alpha)
        log_alpha = optax.apply_updates(st.log_alpha, step)

        targets = jax.tree.map(lambda t, c: (1 - s.tau) * t + s.tau * c, st.targets, critics)
        stats = jnp.stack([loss, jnp.mean(q1), -jnp.mean(logp)])
        return State(actor, critics, targets, log_alpha, actor_opt, critic_opt, alpha_opt), stats
