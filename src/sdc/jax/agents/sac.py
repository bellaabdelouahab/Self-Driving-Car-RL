"""SAC (agents/sac.py) in JAX: the same networks, losses and update order, as pure functions
the trainer compiles together with the simulator."""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from sdc.agents.memory import MemorySettings
from sdc.agents.sac import CONTROLS, LOG_STD_MAX, LOG_STD_MIN, SACSettings

from . import memory as mem

Params = list[dict[str, jax.Array]]  # one dict per layer: a Dense, then its LayerNorm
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


def keras_weights(params: Params) -> list[np.ndarray]:
    """The actor's weights in `agents.sac.mlp`'s order, for `actor.set_weights`."""
    out = []
    for layer in params:
        keys = ("kernel", "bias") if "kernel" in layer else ("gamma", "beta")
        out += [np.asarray(layer[k], np.float32) for k in keys]
    return out


def from_keras(weights: list[np.ndarray], like: Params) -> Params:
    """Keras weights in `agents.sac.mlp`'s order (`net.get_weights()`) as params shaped like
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
    critics: tuple[Params, Params]
    targets: tuple[Params, Params]
    log_alpha: jax.Array
    actor_opt: Any
    critic_opt: Any
    alpha_opt: Any
    memory: Any = None  # mem.Memory, for a driver with one
    memory_opt: Any = None


class Batch(NamedTuple):
    x: jax.Array  # observation and context
    action: jax.Array
    reward: jax.Array  # scaled
    x_next: jax.Array
    done: jax.Array  # terminated, as float


class Stretches(NamedTuple):
    """A batch of stretches of driving (B, L, ...) for a driver with memory."""

    obs: jax.Array
    context: jax.Array
    action: jax.Array
    reward: jax.Array  # scaled
    next_obs: jax.Array
    done: jax.Array  # terminated, as float
    first: jax.Array  # the step starts an episode: the memory starts empty there
    truth: jax.Array  # what the guess head should say (agents.memory.TRUTHS)


class SAC:
    def __init__(
        self,
        inputs: int,
        settings: SACSettings,
        final_learning_rate: float | None = None,
        decay_updates: int = 0,
        memory: MemorySettings | None = None,
        memory_inputs: int = 0,
    ) -> None:
        """With `final_learning_rate`, the rate falls on a cosine to it over `decay_updates`
        (each optimiser counts its own steps, so resuming carries on along the curve)."""
        self.s = settings
        self.inputs = inputs
        self.memory, self.memory_inputs = memory, memory_inputs
        clip = optax.clip_by_global_norm(settings.grad_clip)
        lr: float | optax.Schedule = settings.learning_rate
        if final_learning_rate is not None and decay_updates > 0:
            lr = optax.cosine_decay_schedule(
                settings.learning_rate,
                decay_updates,
                alpha=final_learning_rate / settings.learning_rate,
            )
        self.learning_rate = lr
        self.opt = optax.chain(clip, optax.adam(lr))
        self.target_entropy = -float(CONTROLS)

    def init(self, key: jax.Array) -> State:
        s, k = self.s, jax.random.split(key, 4)
        actor = init_mlp(k[0], self.inputs, 2 * CONTROLS, s.hidden)
        critics = tuple(init_mlp(k[i], self.inputs + CONTROLS, 1, s.hidden) for i in (1, 2))
        log_alpha = jnp.log(jnp.asarray(s.initial_alpha))
        memory = memory_opt = None
        if self.memory is not None:
            m = self.memory
            memory = mem.init_memory(k[3], self.memory_inputs, m.units, m.belief)
            memory_opt = self.opt.init(memory)
        return State(
            actor, critics, jax.tree.map(jnp.copy, critics), log_alpha,  # type: ignore[arg-type]
            self.opt.init(actor), self.opt.init(critics), self.opt.init(log_alpha),
            memory, memory_opt,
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

    @staticmethod
    def _q(critics: tuple[Params, Params], x: jax.Array, a: jax.Array) -> jax.Array:
        xa = jnp.concatenate([x, a], axis=-1)
        return jnp.minimum(mlp(critics[0], xa)[:, 0], mlp(critics[1], xa)[:, 0])

    def update(self, st: State, b: Batch, key: jax.Array) -> tuple[State, jax.Array]:
        """One gradient step, in agents/sac.py's order: critics, actor, alpha, targets.
        Returns the new state and (loss, q, entropy)."""
        s, k1, k2 = self.s, *jax.random.split(key)
        alpha = jnp.exp(st.log_alpha)
        a_next, logp_next = self.policy(st.actor, b.x_next, k1)
        q_next = self._q(st.targets, b.x_next, a_next) - alpha * logp_next
        y = jax.lax.stop_gradient(b.reward + s.gamma * (1.0 - b.done) * q_next)
        xa = jnp.concatenate([b.x, b.action], axis=-1)

        def critic_loss(critics: tuple[Params, Params]) -> tuple[jax.Array, jax.Array]:
            q1, q2 = mlp(critics[0], xa)[:, 0], mlp(critics[1], xa)[:, 0]
            return 0.5 * jnp.mean((q1 - y) ** 2 + (q2 - y) ** 2), q1

        (loss, q1), grads = jax.value_and_grad(critic_loss, has_aux=True)(st.critics)
        step, critic_opt = self.opt.update(grads, st.critic_opt, st.critics)
        critics = optax.apply_updates(st.critics, step)

        def actor_loss(actor: Params) -> tuple[jax.Array, jax.Array]:
            a_new, logp = self.policy(actor, b.x, k2)
            return jnp.mean(alpha * logp - self._q(critics, b.x, a_new)), logp

        (_, logp), grads = jax.value_and_grad(actor_loss, has_aux=True)(st.actor)
        step, actor_opt = self.opt.update(grads, st.actor_opt, st.actor)
        actor = optax.apply_updates(st.actor, step)

        target = jax.lax.stop_gradient(logp + self.target_entropy)
        grad = jax.grad(lambda la: -jnp.mean(la * target))(st.log_alpha)
        step, alpha_opt = self.opt.update(grad, st.alpha_opt, st.log_alpha)
        log_alpha = optax.apply_updates(st.log_alpha, step)

        targets = jax.tree.map(lambda t, c: (1 - s.tau) * t + s.tau * c, st.targets, critics)
        stats = jnp.stack([loss, jnp.mean(q1), -jnp.mean(logp)])
        return st._replace(
            actor=actor, critics=critics, targets=targets, log_alpha=log_alpha,
            actor_opt=actor_opt, critic_opt=critic_opt, alpha_opt=alpha_opt,
        ), stats  # fmt: skip

    def update_stretches(self, st: State, b: Stretches, key: jax.Array) -> tuple[State, jax.Array]:
        """`update` for a driver with memory, on stretches of driving. The memory is rebuilt
        over each stretch's first `burn_in` steps, and the rest are learnt from. The critics'
        loss and the guess loss train the memory; the actor reads its belief as it is.
        Returns the new state and (loss, q, entropy, guess error)."""
        s, m = self.s, self.memory
        assert m is not None
        k1, k2 = jax.random.split(key)
        alpha = jnp.exp(st.log_alpha)
        flat = lambda a: a.reshape((-1, *a.shape[2:]))  # noqa: E731
        learn = (jnp.arange(b.obs.shape[1]) >= m.burn_in).astype(b.reward.dtype)
        w = flat(jnp.broadcast_to(learn, b.reward.shape))
        w = w / w.sum()
        x_mem = jnp.concatenate([b.obs, b.context], axis=-1)
        x_mem_next = jnp.concatenate([b.next_obs, b.context], axis=-1)

        def beliefs(memory: mem.Memory) -> tuple[jax.Array, jax.Array, jax.Array]:
            hs, cs = mem.unroll(memory, x_mem, b.first)
            h_next, _ = mem.step(memory, hs, cs, x_mem_next)
            return mem.belief(memory, hs), mem.belief(memory, h_next), mem.guess(memory, hs)

        def inputs(obs: jax.Array, belief: jax.Array) -> jax.Array:
            return flat(jnp.concatenate([obs, belief, b.context], axis=-1))

        action, reward, done = flat(b.action), flat(b.reward), flat(b.done)

        def critic_loss(
            nets: tuple[tuple[Params, Params], mem.Memory],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            critics, memory = nets
            belief, belief_next, guessed = beliefs(memory)
            x = inputs(b.obs, belief)
            x_next = jax.lax.stop_gradient(inputs(b.next_obs, belief_next))
            a_next, logp_next = self.policy(st.actor, x_next, k1)
            q_next = self._q(st.targets, x_next, a_next) - alpha * logp_next
            y = jax.lax.stop_gradient(reward + s.gamma * (1.0 - done) * q_next)
            xa = jnp.concatenate([x, action], axis=-1)
            q1, q2 = mlp(critics[0], xa)[:, 0], mlp(critics[1], xa)[:, 0]
            td = 0.5 * jnp.sum(w * ((q1 - y) ** 2 + (q2 - y) ** 2))
            error = jnp.sum(w * jnp.mean((flat(guessed) - flat(b.truth)) ** 2, axis=-1))
            return td + m.guess_weight * error, (td, q1, error)

        (_, (loss, q1, error)), (g_critics, g_memory) = jax.value_and_grad(
            critic_loss, has_aux=True
        )((st.critics, st.memory))
        step, critic_opt = self.opt.update(g_critics, st.critic_opt, st.critics)
        critics = optax.apply_updates(st.critics, step)
        step, memory_opt = self.opt.update(g_memory, st.memory_opt, st.memory)
        memory = optax.apply_updates(st.memory, step)

        belief, _, _ = beliefs(memory)
        x = jax.lax.stop_gradient(inputs(b.obs, belief))

        def actor_loss(actor: Params) -> tuple[jax.Array, jax.Array]:
            a_new, logp = self.policy(actor, x, k2)
            return jnp.sum(w * (alpha * logp - self._q(critics, x, a_new))), logp

        (_, logp), grads = jax.value_and_grad(actor_loss, has_aux=True)(st.actor)
        step, actor_opt = self.opt.update(grads, st.actor_opt, st.actor)
        actor = optax.apply_updates(st.actor, step)

        target = jax.lax.stop_gradient(logp + self.target_entropy)
        grad = jax.grad(lambda la: -jnp.sum(w * la * target))(st.log_alpha)
        step, alpha_opt = self.opt.update(grad, st.alpha_opt, st.log_alpha)
        log_alpha = optax.apply_updates(st.log_alpha, step)

        targets = jax.tree.map(lambda t, c: (1 - s.tau) * t + s.tau * c, st.targets, critics)
        stats = jnp.stack([loss, jnp.sum(w * q1), -jnp.sum(w * logp), error])
        return State(
            actor, critics, targets, log_alpha, actor_opt, critic_opt, alpha_opt,
            memory, memory_opt,
        ), stats  # fmt: skip
