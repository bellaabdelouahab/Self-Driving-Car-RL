"""The general learner: SAC that measures its inputs and rewards itself, so the same settings fit
every task. It can remember, with an LSTM that learns by guessing what it will sense next."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sdc.drivers.sac import SACSettings
from sdc.general.memory import Memory
from sdc.general.tasks import Task
from sdc.gpu.sac import MOST, SAC, Batch
from sdc.settings import Settings, SettingsError

Carry = dict[str, Any]


@dataclass(frozen=True)
class LearnerSettings(Settings):
    """The same for every task. Only the number of steps to practise may differ."""

    looks: int = 1  # how many moments it sees at once, the newest first
    memory: int = 0  # size of its model of the world (memory.py), 0 = none
    ahead: int = 5  # how many steps into the future that model guesses
    stretch: int = 16  # with a memory, it learns from stretches of this many steps ...
    lead_in: int = 16  # ... after watching this many before them
    batch: int = 2048
    updates_per_batch: float = 8.0  # times each step is learned from, on average
    learning_rate: float = 3e-4
    last_rate: float = 0.1  # share of it left at the end of practice, falling all along
    gamma: float = 0.99
    tries_kept: float = 2.0  # how many whole tries of every copy the replay holds
    most_kept: int = 2_000_000  # steps
    warm_up: int = 10_000  # random steps first
    hidden: tuple[int, ...] = (256, 256)
    entropy_reward: bool = True
    # begin with every copy at another point of its time, so they don't all run out of it at once
    spread_starts: bool = True
    unit_weights: bool = False  # keep the hidden weights at a fixed size
    atoms: int = 101  # critics give the chances of this many returns instead of their mean, 0 = no
    first_alpha: float = 0.01  # how much acting at random is worth to begin with
    critics: int = 2  # how many judge its actions, in two groups
    careful: bool = False  # believe the lower of the two groups instead of their average
    tau: float = 0.005  # how fast the critics' targets follow them
    average: float = 0.999  # the tested player is a running average of the learning one

    def validate(self) -> None:
        if self.looks < 1 or self.batch < 1 or self.updates_per_batch <= 0:
            raise SettingsError("looks, batch and updates_per_batch must be positive")
        if not 0 < self.last_rate <= 1:
            raise SettingsError("last_rate must be above 0 and at most 1")
        if self.critics < 2 or self.critics % 2:
            raise SettingsError("critics must be an even number, 2 or more")
        if self.memory and not 1 <= self.ahead <= self.stretch:
            raise SettingsError("ahead must be from 1 to the length of a stretch")
        if self.memory and (self.looks > 1 or self.batch % self.stretch or self.lead_in < 0):
            raise SettingsError("a memory needs looks = 1 and whole stretches in a batch")


class Seen:
    """Running mean and spread of what comes in, to bring every number to about -1..1."""

    @staticmethod
    def start(size: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        return jnp.zeros(size), jnp.ones(size), jnp.asarray(1e-4)

    @staticmethod
    def add(s: Any, x: jax.Array) -> Any:
        mean, var, count = s
        n, new, spread = len(x), x.mean(0), x.var(0)
        total, gap = count + n, new - mean
        var = (var * count + spread * n + gap**2 * count * n / total) / total
        return mean + gap * n / total, var, total

    @staticmethod
    def scale(s: Any, x: jax.Array) -> jax.Array:
        return jnp.clip((x - s[0]) / jnp.sqrt(s[1] + 1e-6), -10, 10)


class Learner:
    def __init__(
        self,
        task: Task,
        settings: LearnerSettings | None = None,
        exam: Task | None = None,
        steps: int = 0,
    ) -> None:
        """`exam` is the task it is tested on, such as roads it never practised on. `steps` is how
        long it will practise, for `last_rate`."""
        self.task, self.exam, self.s = task, exam or task, settings or LearnerSettings()
        s, n = self.s, task.copies
        self.inputs = (task.senses + task.actions) * s.looks  # each moment with the last action
        self.kept = min(
            max(int(task.max_steps * s.tries_kept), 2 * s.batch // n + 2, s.lead_in + s.stretch),
            s.most_kept // n,
        )
        lessons = int(steps * s.updates_per_batch / s.batch) if s.last_rate < 1 else 0
        self.memory = (
            Memory(self.inputs, task.actions, s.memory, s.ahead, s.last_rate, lessons)
            if s.memory
            else None
        )
        sac = SACSettings(
            gamma=s.gamma,
            learning_rate=s.learning_rate,
            batch_size=s.batch,
            hidden=s.hidden,
            initial_alpha=s.first_alpha,
            tau=s.tau,
        )
        self.sac = SAC(
            self.inputs + s.memory, sac, s.learning_rate * s.last_rate, lessons,
            average_critics=not s.careful, beta2=0.95,
            entropy_reward=s.entropy_reward, controls=task.actions,
            unit_weights=s.unit_weights, atoms=s.atoms, critics=s.critics,
        )  # fmt: skip
        # steps of every copy between two updates, or updates after each step
        per_step = n * s.updates_per_batch / s.batch
        self.steps, self.updates = max(1, round(1 / per_step)), max(1, round(per_step))
        self._round = jax.jit(self._play_and_learn, donate_argnums=0)
        self._test = jax.jit(self._play_test)

    # --- playing ---

    def _moment(self, obs: jax.Array, action: jax.Array) -> jax.Array:
        return jnp.concatenate([obs, action], axis=1)

    def start(self, key: jax.Array) -> Carry:
        t, n = self.task, self.task.copies
        k1, k2, k3 = jax.random.split(key, 3)
        state, obs = t.reset(k1)
        if self.s.spread_starts:
            state = t.spread(state, jax.random.fold_in(key, 8))
        now = self._moment(obs, jnp.zeros((n, t.actions)))
        sac = self.sac.init(k2)
        rows = (self.kept, n)
        c = {
            "state": state,
            "looks": jnp.repeat(now[:, None], self.s.looks, axis=1),
            "sac": sac,
            "average": jax.tree.map(jnp.copy, sac.actor),
            "seen": Seen.start(now.shape[1]),
            "gain": jnp.zeros(n),  # reward added up with older ones fading, to know their size
            "gains": Seen.start(1),
            "most": jnp.zeros(()),  # the largest one, either way
            "replay": {
                "x": jnp.zeros((*rows, self.s.looks, now.shape[1])),
                "x_next": jnp.zeros((*rows, now.shape[1])),
                "action": jnp.zeros((*rows, t.actions)),
                "reward": jnp.zeros(rows),
                "failed": jnp.zeros(rows),
            },
            "at": jnp.zeros((), jnp.int32),
            "key": k3,
        }
        if self.memory is not None:
            c |= self.memory.start(jax.random.fold_in(key, 9), n)
            c["replay"] |= self.memory.rows(rows)
        return c

    def _view(self, seen: Any, looks: jax.Array) -> jax.Array:
        return Seen.scale(seen, looks).reshape(len(looks), -1)

    def _play(self, c: Carry, _: None) -> tuple[Carry, jax.Array]:
        t, n = self.task, self.task.copies
        key, k1, k2, k3 = jax.random.split(c["key"], 4)
        x, extra = self._view(c["seen"], c["looks"]), {}
        if self.memory is not None:
            extra = self.memory.before(c)
            c = {**c, **self.memory.watch(c["lstm"], c, x)}
            x = jnp.concatenate([x, c["h"]], axis=1)
        chosen = self.sac.policy(c["sac"].actor, x, k1)[0]
        random = jax.random.uniform(k2, (n, t.actions), minval=-1.0, maxval=1.0)
        action = jnp.where(c["at"] * n >= self.s.warm_up, chosen, random)
        state, out = t.step(c["state"], action, k3)
        over = out.failed | out.out_of_time
        row = {
            "x": c["looks"],
            "x_next": self._moment(out.last_obs, action),
            "action": action,
            "reward": out.reward,
            "failed": out.failed.astype(jnp.float32),
            **extra,
        }
        if self.memory is not None:
            c = {**c, **self.memory.forget(c, over)}
        i = c["at"] % self.kept
        gain = c["gain"] * self.s.gamma + out.reward
        now = self._moment(out.obs, jnp.where(over[:, None], 0.0, action))
        # a new try remembers nothing of the last one
        looks = jnp.concatenate([now[:, None], c["looks"][:, :-1]], axis=1)
        looks = jnp.where(over[:, None, None], now[:, None], looks)
        return {
            **c,
            "state": state,
            "looks": looks,
            "seen": Seen.add(c["seen"], now),
            "gain": jnp.where(over, 0.0, gain),
            "gains": Seen.add(c["gains"], gain[:, None]),
            "most": jnp.maximum(c["most"], jnp.abs(gain).max()),
            "replay": {k: v.at[i].set(row[k].astype(v.dtype)) for k, v in c["replay"].items()},
            "at": c["at"] + 1,
            "key": key,
        }, out.reward.mean()

    # --- learning ---

    def _size(self, c: Carry) -> jax.Array:
        """What to divide rewards by."""
        size = jnp.sqrt(c["gains"][1][0] + 1e-6)
        return jnp.maximum(size, c["most"] / MOST) if self.s.atoms else size

    def _batch(self, c: Carry, key: jax.Array) -> Batch:
        k1, k2 = jax.random.split(key)
        i = jax.random.randint(k1, (self.s.batch,), 0, jnp.minimum(c["at"], self.kept))
        j = jax.random.randint(k2, (self.s.batch,), 0, self.task.copies)
        r = {k: v[i, j] for k, v in c["replay"].items()}
        x_next = jnp.concatenate([r["x_next"][:, None], r["x"][:, :-1]], axis=1)
        size = self._size(c)
        return Batch(
            self._view(c["seen"], r["x"]), r["action"], r["reward"] / size,
            self._view(c["seen"], x_next), r["failed"],
        )  # fmt: skip

    def _stretches(self, c: Carry, lstm: Any, key: jax.Array) -> tuple[Batch, Any]:
        """Stretches of driving with what the memory makes of them now. Also teaches it."""
        assert self.memory is not None
        s, r = self.s, c["replay"]
        k1, k2 = jax.random.split(key)
        n, length = s.batch // s.stretch, s.lead_in + s.stretch
        held = jnp.minimum(c["at"], self.kept)
        begin = jax.random.randint(k1, (n,), 0, held - length + 1) + c["at"] - held
        t = (begin[:, None] + jnp.arange(length)) % self.kept
        j = jax.random.randint(k2, (n, 1), 0, self.task.copies)
        part = {k: r[k][t, j] for k in ("x_next", "action", "reward", "failed", "first")}
        part["reward"] /= self._size(c)
        x = part["x"] = Seen.scale(c["seen"], r["x"][t, j, 0])
        x_next = part["x_next"] = Seen.scale(c["seen"], part["x_next"])
        first = (r["h"][t[:, 0], j[:, 0]], r["c"][t[:, 0], j[:, 0]])
        lstm, h, h_next = self.memory.learn(lstm, first, part, s.lead_in)

        def flat(a: jax.Array) -> jax.Array:
            return a[:, s.lead_in :].reshape(n * s.stretch, *a.shape[2:])

        return Batch(
            jnp.concatenate([flat(x), flat(h)], axis=1), flat(part["action"]),
            flat(part["reward"]), jnp.concatenate([flat(x_next), flat(h_next)], axis=1),
            flat(part["failed"]),
        ), lstm  # fmt: skip

    def _play_and_learn(self, c: Carry, rounds: jax.Array) -> tuple[Carry, jax.Array]:
        def learn(c: Carry) -> Carry:
            def one(now: Any, key: jax.Array) -> tuple[Any, None]:
                k1, k2 = jax.random.split(key)
                sac, average, lstm = now
                if self.memory is None:
                    batch = self._batch(c, k1)
                else:
                    batch, lstm = self._stretches(c, lstm, k1)
                sac, _ = self.sac.update(sac, batch, k2)
                keep = self.s.average
                average = jax.tree.map(lambda a, b: keep * a + (1 - keep) * b, average, sac.actor)
                return (sac, average, lstm), None

            key, k = jax.random.split(c["key"])
            keys = jax.random.split(k, self.updates)
            now = (c["sac"], c["average"], (c.get("lstm"), c.get("lstm_opt")))
            (sac, average, (lstm, opt)), _ = jax.lax.scan(one, now, keys)
            if self.memory is not None:
                c = {**c, "lstm": lstm, "lstm_opt": opt}
            return {**c, "sac": sac, "average": average, "key": key}

        def both(c: Carry, _: jax.Array) -> tuple[Carry, jax.Array]:
            c, reward = jax.lax.scan(self._play, c, None, self.steps)
            ready = c["at"] * self.task.copies >= max(self.s.warm_up, self.s.batch)
            if self.memory is not None:
                ready &= c["at"] >= self.s.lead_in + self.s.stretch
            return jax.lax.cond(ready, learn, lambda c: c, c), reward.mean()

        return jax.lax.scan(both, c, rounds)

    # --- testing ---

    def _play_test(self, c: Carry, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The first try of every copy without exploring: its reward, and whether it failed."""
        t, n = self.exam, self.exam.copies
        k1, k2 = jax.random.split(key)
        state, obs = t.reset(k1)
        now = self._moment(obs, jnp.zeros((n, t.actions)))
        looks = jnp.repeat(now[:, None], self.s.looks, axis=1)

        def one(carry: Any, key: jax.Array) -> tuple[Any, None]:
            state, looks, alive, total, failed, held = carry
            x = self._view(c["seen"], looks)
            if self.memory is not None:
                held = self.memory.watch(c["lstm"], held, x)
                x = jnp.concatenate([x, held["h"]], axis=1)
            action = self.sac.deterministic(c["average"], x)
            state, out = t.step(state, action, key)
            total, failed = total + alive * out.reward, failed | (alive & out.failed)
            alive = alive & ~(out.failed | out.out_of_time)
            now = self._moment(out.obs, action)
            looks = jnp.concatenate([now[:, None], looks[:, :-1]], axis=1)
            return (state, looks, alive, total, failed, held), None

        held = {} if self.memory is None else self.memory.empty(n)
        begin = (state, looks, jnp.ones(n, bool), jnp.zeros(n), jnp.zeros(n, bool), held)
        (_, _, _, total, failed, _), _ = jax.lax.scan(one, begin, jax.random.split(k2, t.max_steps))
        return total.mean(), failed.mean()

    def run(self, steps: int, seed: int = 0, tests: int = 10) -> list[dict[str, float]]:
        """Practise for `steps` in all, tested `tests` times along the way on new starts."""
        c = self.start(jax.random.key(seed))
        rounds = max(1, round(steps / tests / (self.steps * self.task.copies)))
        out = []
        for k in range(tests):
            c, _ = self._round(c, jnp.arange(rounds))
            total, failed = self._test(c, jax.random.key(1_000_000 + k))
            done = int(np.asarray(c["at"])) * self.task.copies
            out.append({"steps": done, "reward": float(total), "failed": float(failed)})
        self.carry = c
        return out

    def run_many(self, steps: int, seeds: list[int], tests: int = 10) -> list[list[dict[str, Any]]]:
        """`run` for several seeds at once, which on a GPU takes little longer than one. Only for
        small tasks: each has a replay of its own. The players are not kept."""
        c = jax.vmap(self.start)(jax.vmap(jax.random.key)(jnp.asarray(seeds)))
        practise = jax.jit(jax.vmap(self._play_and_learn, in_axes=(0, None)), donate_argnums=0)
        test = jax.jit(jax.vmap(self._play_test, in_axes=(0, None)))
        rounds = max(1, round(steps / tests / (self.steps * self.task.copies)))
        out: list[list[dict[str, Any]]] = [[] for _ in seeds]
        for k in range(tests):
            c, _ = practise(c, jnp.arange(rounds))
            total, failed = test(c, jax.random.key(1_000_000 + k))
            done = (k + 1) * rounds * self.steps * self.task.copies
            for row, reward, share in zip(out, total, failed, strict=True):
                row.append({"steps": done, "reward": float(reward), "failed": float(share)})
        return out

    # --- keeping what it learned ---

    def _player(self, c: Carry) -> Carry:
        """The part of `c` that drives, without the replay and what only learning needs."""
        return {k: c[k] for k in ("average", "seen", "lstm") if k in c}

    def save(self, path: Path) -> None:
        values = jax.tree.leaves(self._player(self.carry))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, *(np.asarray(v) for v in values))

    def load(self, path: Path) -> None:
        """Take over a saved player. It must have the same settings and task."""
        shapes = jax.eval_shape(self.start, jax.random.key(0))
        wanted, tree = jax.tree.flatten(self._player(shapes))
        with np.load(path) as data:
            values = [jnp.asarray(data[f"arr_{i}"]) for i in range(len(data.files))]
        if [v.shape for v in values] != [w.shape for w in wanted]:
            raise ValueError(f"{path} was saved with other settings or for another task")
        self.carry = jax.tree.unflatten(tree, values)

    def test(self, seed: int) -> tuple[float, float]:
        """Mean reward of a try, and the share that failed."""
        total, failed = self._test(self.carry, jax.random.key(1_000_000 + seed))
        return float(total), float(failed)
