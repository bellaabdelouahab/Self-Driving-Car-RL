"""The part of GPU training that is compiled into one call: drive, remember, learn.

It does what the loop in training/trainer.py does, for a thousand cars at once. Nothing leaves
the GPU in between, which is what makes it fast. JAX compiles functions that take everything
they change as an argument and return the new version, so all of it (the cars, the networks,
the replay) travels in one dictionary, `carry`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from sdc.drivers.memory import GUESSES, feel_columns
from sdc.gpu import goals
from sdc.gpu import memory as mem
from sdc.gpu.env import GpuEnv
from sdc.gpu.sac import SAC, Batch
from sdc.settings import SettingsError
from sdc.simulator import rewards
from sdc.simulator.car_condition import motion_inputs
from sdc.simulator.env import End
from sdc.training.settings import GpuSettings, TrainSettings

Carry = dict[str, Any]


def empty_replay(capacity: int, obs: int, memory: bool) -> dict[str, jax.Array]:
    """The replay (drivers/replay.py) on the GPU. Each row keeps the reward weights and grip it
    was driven with, from which `GpuEnv.contexts` rebuilds its context."""
    terms = len(rewards.TERMS)
    replay = {
        "obs": jnp.zeros((capacity, obs), jnp.float32),
        "next_obs": jnp.zeros((capacity, obs), jnp.float32),
        "action": jnp.zeros((capacity, 3), jnp.float32),
        "terms": jnp.zeros((capacity, terms), jnp.float32),
        "weights": jnp.zeros((capacity, terms), jnp.float32),
        "grip": jnp.ones(capacity, jnp.float32),
        "terminated": jnp.zeros(capacity, jnp.float32),
    }
    if memory:  # what the memory learns from: where drives start, and the right answers
        replay["first"] = jnp.zeros(capacity, bool)
        replay["answers"] = jnp.zeros((capacity, len(GUESSES)), jnp.float32)
    return replay


class Loop:
    def __init__(self, env: GpuEnv, settings: TrainSettings, gpu: GpuSettings) -> None:
        self.env, self.s, self.gpu = env, settings, gpu
        s = settings
        self.capacity = s.sac.replay_size
        self.ready_at = max(s.sac.learning_starts, s.sac.batch_size)  # steps before learning
        self.senses = env.obs_size  # numbers the driver sees
        self.memory: mem.MemoryLearner | None = None
        if s.memory is not None:
            feels = feel_columns(s.env.lidar.beams, motion_inputs(s.env))
            self.memory = mem.MemoryLearner(s.memory, feels)
            self.senses += len(GUESSES)  # its guesses come after the observation
            self.capacity -= self.capacity % env.n  # whole steps of every car
            if self.capacity < env.n * s.memory.sequence:
                raise SettingsError("memory: the replay must hold a stretch of every car")
            self.ready_at = max(self.ready_at, env.n * s.memory.sequence)
        updates = round(max(s.transitions - s.sac.learning_starts, 0) * s.sac.replay_ratio)
        inputs = self.senses + env.context_size
        self.sac = SAC(
            inputs, s.sac, gpu.final_learning_rate, updates, gpu.average_critics, gpu.adam_beta2,
            gpu.entropy_reward,
        )  # fmt: skip
        self.keep = gpu.average_driver
        self.updates_per_call = max(1, round(env.n * gpu.steps_per_call * s.sac.replay_ratio))
        self.fixed_weights = jnp.broadcast_to(
            jnp.asarray(s.env.rewards.vector(), jnp.float32), (env.n, len(rewards.TERMS))
        )
        self.learned = ("loss", "q", "entropy") + (("guess_error",) if self.memory else ())

    def start(self, key: jax.Array, stage: int | None) -> Carry:
        """Everything at the start of a run. `stage` is the curriculum's, if there is one."""
        n = self.env.n
        cars, obs = self.env.reset(key)
        if self.gpu.spread_starts:
            age = jax.random.randint(
                jax.random.fold_in(key, 5), (n,), 0, self.env.settings.max_steps
            )
            cars = cars._replace(steps=age)
        carry: Carry = {
            "cars": cars,
            "obs": obs,
            "ret": jnp.zeros(n),  # reward so far in each drive
            "sac": self.sac.init(jax.random.fold_in(key, 1)),
            "replay": empty_replay(self.capacity, self.senses, self.memory is not None),
            "next": jnp.zeros((), jnp.int32),  # the replay row to write next
            "size": jnp.zeros((), jnp.int32),  # rows filled
            "key": jax.random.fold_in(key, 2),  # where random numbers come from
        }
        if self.keep > 0:
            carry["average"] = jax.tree.map(jnp.copy, carry["sac"].actor)
        if stage is not None:
            carry["stage"] = jnp.asarray(stage, jnp.int32)
            carry["weights"] = self.goal_weights(stage, jax.random.fold_in(key, 3))
        if self.memory is not None:
            carry["memory"], carry["memory_opt"] = self.memory.init(jax.random.fold_in(key, 4))
            carry["h"], carry["c"] = (jnp.zeros((n, self.memory.s.units)) for _ in range(2))
            carry["first"] = jnp.ones(n, bool)
            carry |= self._add_guesses(carry, obs, carry["first"])
        return carry

    def goal_weights(self, stage: jax.Array | int, key: jax.Array) -> jax.Array:
        """Reward weights for every car starting a drive: the run's own, until the curriculum
        gets to drawing them."""
        s = self.s
        drawn = goals.sample_weights(s.generalist, s.sac.gamma, key, self.env.n)
        return jnp.where(jnp.asarray(stage) >= goals.SAMPLED, drawn, self.fixed_weights)

    # --- one call ---

    def call(self, carry: Carry) -> tuple[Carry, jax.Array]:
        """`steps_per_call` steps of every car, then the learning they pay for. Also returns
        sums over the drives that ended (how many, laps, crashes, reward) and `learned`."""
        carry, drives = jax.lax.scan(self._drive, carry, None, self.gpu.steps_per_call)
        ready = carry["size"] >= self.ready_at
        carry, learned = jax.lax.cond(ready, self._learn, self._wait, carry)
        return carry, jnp.concatenate([drives.sum(axis=0), learned])

    def _drive(self, carry: Carry, _: None) -> tuple[Carry, jax.Array]:
        """One step: choose an action for every car, move them, remember what happened."""
        n = self.env.n
        key, k_policy, k_random, k_env, k_goal = jax.random.split(carry["key"], 5)
        obs, grip = carry["obs"], carry["cars"].grip
        weights = carry.get("weights", self.fixed_weights)

        x = jnp.concatenate([obs, self.env.contexts(weights, grip)], axis=1)
        action = jnp.where(
            carry["size"] >= self.ready_at,
            self.sac.policy(carry["sac"].actor, x, k_policy)[0],
            jax.random.uniform(k_random, (n, 3), minval=-1.0, maxval=1.0),
        )
        cars, out = self.env.step(carry["cars"], self._to_controls(action), k_env)
        done = out.terminated | out.truncated

        seen: Carry = {"obs": out.obs}
        last_obs, extra = out.final_obs, {}
        if self.memory is not None:
            extra = {"first": carry["first"], "answers": mem.answers(carry["cars"])}
            seen = {**self._add_guesses(carry, out.obs, done), "first": done}
            # a drive that just ended keeps the guesses it had
            last_obs = jnp.concatenate([last_obs, obs[:, self.env.obs_size :]], axis=1)
        happened = {
            "obs": obs,
            "next_obs": jnp.where(done[:, None], last_obs, seen["obs"]),
            "action": action,
            "terms": out.terms.astype(jnp.float32),
            "weights": weights,
            "grip": grip,
            "terminated": out.terminated,
            **extra,
        }
        total = carry["ret"] + goals.combine(out.terms, weights)
        crashed = (out.end == End.CRASH) | (out.end == End.SPIN) | (out.end == End.STALL)
        drives = jnp.stack(
            [
                done.sum(),
                jnp.where(done, out.episode_laps, 0.0).sum(),
                (crashed & done).sum(),
                jnp.where(done, total, 0.0).sum(),
            ]
        )
        carry = {
            **carry,
            **seen,
            "cars": cars,
            "ret": jnp.where(done, 0.0, total),
            **self._remember(carry, happened),
            "key": key,
        }
        if "weights" in carry:  # cars starting over draw their next goal
            fresh = self.goal_weights(carry["stage"], k_goal)
            carry["weights"] = jnp.where(done[:, None], fresh, weights)
        return carry, drives

    def _to_controls(self, action: jax.Array) -> jax.Array:
        """`sac.to_env`."""
        brake, rest = action[:, 2], self.s.sac.handbrake_rest
        if rest == "never":
            return action.at[:, 2].set(0.0)
        return action.at[:, 2].set(jnp.maximum(brake, 0) if rest == "off" else (brake + 1) / 2)

    def _remember(self, carry: Carry, happened: dict[str, jax.Array]) -> Carry:
        n = self.env.n
        rows = (carry["next"] + jnp.arange(n)) % self.capacity
        replay = carry["replay"]
        return {
            "replay": {name: replay[name].at[rows].set(happened[name]) for name in replay},
            "next": (carry["next"] + n) % self.capacity,
            "size": jnp.minimum(carry["size"] + n, self.capacity),
        }

    def _add_guesses(self, carry: Carry, obs: jax.Array, first: jax.Array) -> Carry:
        """The observation with the memory's guesses after it, and the memory itself. Cars
        starting a drive (`first`) start with an empty one."""
        assert self.memory is not None
        h, c = (jnp.where(first[:, None], 0.0, carry[k]) for k in ("h", "c"))
        h, c = mem.step(carry["memory"], h, c, obs[:, self.memory.feels])
        guesses = mem.guess(carry["memory"], h)
        return {"obs": jnp.concatenate([obs, guesses], axis=1), "h": h, "c": c}

    # --- learning ---

    def _wait(self, carry: Carry) -> tuple[Carry, jax.Array]:
        return carry, jnp.full(len(self.learned), jnp.nan)

    def _learn(self, carry: Carry) -> tuple[Carry, jax.Array]:
        def one(now: tuple[Any, Any, jax.Array], _: None) -> tuple[Any, jax.Array]:
            state, average, key = now
            key, k_rows, k_sac, k_share, k_goal = jax.random.split(key, 5)
            batch = self._sample(carry, k_rows, k_share, k_goal)
            state, stats = self.sac.update(state, batch, k_sac)
            if average is not None:
                keep = self.keep
                average = jax.tree.map(
                    lambda a, new: keep * a + (1 - keep) * new, average, state.actor
                )
            return (state, average, key), stats

        now = (carry["sac"], carry.get("average"), carry["key"])
        (state, average, key), stats = jax.lax.scan(one, now, None, self.updates_per_call)
        carry, learned = {**carry, "sac": state, "key": key}, stats.mean(axis=0)
        if average is not None:
            carry["average"] = average
        if self.memory is not None:
            carry, wrong = self._learn_the_car(self.memory, carry)
            learned = jnp.append(learned, wrong)
        return carry, learned

    def _sample(
        self, carry: Carry, k_rows: jax.Array, k_share: jax.Array, k_goal: jax.Array
    ) -> Batch:
        """Random steps from the replay. With a generalist, a share of them is scored for
        another goal than they were driven with (`Curriculum.relabel`)."""
        s, n, g = self.s, self.s.sac.batch_size, self.s.generalist
        rows = jax.random.randint(k_rows, (n,), 0, carry["size"])
        r = {name: column[rows] for name, column in carry["replay"].items()}
        stage = carry.get("stage", 0)
        change = (stage >= goals.SAMPLED) & (jax.random.uniform(k_share, (n,)) < g.relabel_share)
        drawn = goals.sample_weights(g, s.sac.gamma, k_goal, n)
        weights = jnp.where(change[:, None], drawn, jnp.nan)  # NaN keeps the row's own
        context = self.env.contexts(r["weights"], r["grip"])
        reward, context = goals.relabel(context, r["terms"], weights)
        return Batch(
            jnp.concatenate([r["obs"], context], axis=1),
            r["action"],
            reward * s.sac.reward_scale,
            jnp.concatenate([r["next_obs"], context], axis=1),
            r["terminated"],
        )

    def _learn_the_car(self, memory: mem.MemoryLearner, carry: Carry) -> tuple[Carry, jax.Array]:
        """The memory's own learning: guess what is different about the car."""
        n, r = self.env.n, carry["replay"]
        full = carry["size"] >= self.capacity
        oldest = jnp.where(full, carry["next"] // n, 0)

        def one(now: tuple[Any, Any], key: jax.Array) -> tuple[tuple[Any, Any], jax.Array]:
            i = memory.rows(key, n, oldest, carry["size"] // n, self.capacity // n)
            p, opt, wrong = memory.update(*now, r["obs"][i], r["first"][i], r["answers"][i])
            return (p, opt), wrong

        key, k1 = jax.random.split(carry["key"])
        keys = jax.random.split(k1, memory.s.updates)
        (p, opt), wrong = jax.lax.scan(one, (carry["memory"], carry["memory_opt"]), keys)
        return {**carry, "memory": p, "memory_opt": opt, "key": key}, wrong.mean()
