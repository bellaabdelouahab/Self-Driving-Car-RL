"""Training with everything on the GPU: thousands of cars and SAC compiled into one call.

Each call drives every car `steps_per_call` steps, stores them in a replay buffer that never
leaves the device, then makes that many transitions' worth of updates. Only logs,
evaluations and checkpoints come back to the host. Evaluation runs the exported actor on the
NumPy env, so a JAX-trained policy is scored by the reference simulator, the way every other
run is, and its run folder is like any other (`best.keras`, `eval.csv`, `train.csv`).

Checkpoints from before reward terms were added (a narrower context) resume with zero weights
for the new context columns, and `init_from` starts a new run from another one's networks,
saved by this trainer or by the Keras one.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from sdc.agents import sac as keras_sac
from sdc.agents.memory import Remembering, memory_path
from sdc.agents.nets import fit, widen_rows
from sdc.jax.agents import memory as mem
from sdc.jax.agents.sac import SAC, Batch, State, Stretches, from_keras, keras_weights
from sdc.jax.sim import JaxEnv
from sdc.jax.training import generalist
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.env import BRAKE_FAILURE, PULL, SENSITIVITY, End
from sdc.sim.track import Track
from sdc.sim.track_gen import TrackPool
from sdc.training.context import Curriculum
from sdc.training.library import EvalRecorder
from sdc.training.trainer import TrainSettings, evaluate, init_run, track_file

log = logging.getLogger(__name__)


class Replay:
    """Ring buffer on the device. Each row keeps the reward weights and tyre grip it was driven
    with, from which `JaxEnv.contexts` rebuilds its context."""

    @staticmethod
    def empty(capacity: int, obs: int, memory: bool = False) -> dict[str, jax.Array]:
        # for a driver with memory, rows are written a step of every car at a time, so car c's
        # steps sit `cars` rows apart and stretches of them can be read back
        extra = (
            {
                "first": jnp.zeros(capacity, bool),
                "truth": jnp.zeros((capacity, len(mem.TRUTHS)), jnp.float32),
            }
            if memory
            else {}
        )
        return {
            **extra,
            "obs": jnp.zeros((capacity, obs), jnp.float32),
            "next_obs": jnp.zeros((capacity, obs), jnp.float32),
            "action": jnp.zeros((capacity, 3), jnp.float32),
            "terms": jnp.zeros((capacity, len(rewards.TERMS)), jnp.float32),
            "weights": jnp.zeros((capacity, len(rewards.TERMS)), jnp.float32),
            "grip": jnp.ones(capacity, jnp.float32),
            "terminated": jnp.zeros(capacity, jnp.float32),
        }


def truths(c: Any) -> jax.Array:
    """What the guess head should say for each car (agents.memory.TRUTHS), (cars, 5)."""
    on = c.steps[:, None] >= c.disturb_at
    return jnp.stack(
        [
            c.grip - 1,
            jnp.where(on[:, PULL], c.pull, 0.0),
            jnp.where(on[:, BRAKE_FAILURE], 1 - c.brake_kept, 0.0),
            jnp.where(on[:, SENSITIVITY], c.gain[:, 0] - 1, 0.0),
            jnp.where(on[:, SENSITIVITY], c.gain[:, 1] - 1, 0.0),
        ],
        axis=1,
    ).astype(jnp.float32)


def widened(saved: list[np.ndarray], like: Any) -> list[np.ndarray]:
    """Checkpoint leaves for the tree `like`. The agent's first-layer kernels, and their Adam
    moments, from before reward terms were added get zero rows for the new context columns:
    at the end of the actor's inputs, before the action in the critics'."""
    paths = jax.tree_util.tree_flatten_with_path(like)[0]
    if len(paths) != len(saved):
        raise SettingsError(f"a checkpoint of {len(saved)} arrays doesn't fit {len(paths)}")
    out = []
    for (path, leaf), array in zip(paths, saved, strict=True):
        key = jax.tree_util.keystr(path)
        if array.shape != leaf.shape and key.startswith("['sac']"):
            critic = ".critic" in key or ".target" in key
            array = widen_rows(array, leaf.shape[0], keras_sac.CONTROLS if critic else 0)
        out.append(array)
    return out


class JaxTrainer:
    def __init__(self, folder: Path, settings: TrainSettings | None = None) -> None:
        self.folder = folder
        saved = folder / "settings.json"
        if saved.exists():
            self.settings = s = TrainSettings.load(saved)
            if settings is not None and settings != s:
                raise SettingsError(f"{folder} already holds a run with different settings")
        else:
            self.settings = s = settings or TrainSettings()
            folder.mkdir(parents=True, exist_ok=True)
            s.save(saved)
        if s.jax is None or s.algorithm != "sac":
            raise SettingsError("the JAX trainer trains SAC, with `jax` settings")
        if s.safety is not None or s.demos:
            raise SettingsError("the JAX trainer has no safety layer or demos yet")
        jx = s.jax
        self.car = Car.builtin(s.car)
        drawn = [Track.load(str(track_file(name))) for name in s.track_files]
        tracks = TrackPool(s.train_tracks, seed=s.seed, settings=s.tracks, extra=drawn).tracks
        self.eval_tracks = TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks
        self.env = env = JaxEnv(self.car, tracks, s.env, jx.cars, s.seed)
        decay = round(max(s.transitions - s.sac.learning_starts, 0) * s.sac.replay_ratio)
        m = self.memory = s.memory
        belief = m.belief if m is not None else 0
        self.sac = SAC(
            env.obs_size + belief + env.context_size, s.sac, jx.final_learning_rate, decay,
            memory=m, memory_inputs=env.obs_size + env.context_size,
        )  # fmt: skip
        self.capacity = s.sac.replay_size
        if m is not None:
            self.capacity = s.sac.replay_size // jx.cars * jx.cars
            if self.capacity < jx.cars * m.sequence:
                raise SettingsError("memory: the replay must hold a stretch of every car")
        # plays the exported actor in evaluations, and saves it as best.keras; on the CPU,
        # so TensorFlow doesn't take the GPU memory JAX has reserved
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        self.player = keras_sac.SAC(
            env.obs_size + belief, env.context_size, s.sac.replace(batch_size=1, replay_size=1)
        )
        self.learned_names = ("loss", "q", "entropy") + (("guess",) if m is not None else ())
        self.updates_per_call = max(1, round(jx.cars * jx.steps_per_call * s.sac.replay_ratio))
        self.transitions = self.updates = self.episodes = 0
        self.best = -np.inf
        self.next_eval, self.next_checkpoint = s.eval_every, s.checkpoint_every
        self.safest = (-float("inf"), 0.0)
        self.next_log = s.log_every
        key = jax.random.key(s.seed)
        cars, obs = env.reset(key)
        # a generalist draws each car's reward weights as its episode starts (see generalist.py)
        self.curriculum: Curriculum | None = None
        self.base = jnp.asarray(s.env.rewards.vector(), jnp.float32)
        extra: dict[str, Any] = {}
        if s.generalist.enabled:
            self.curriculum = Curriculum(s.generalist, s.env.rewards, s.env.drift, s.sac.gamma)
            self.curriculum.stage = stage = generalist.jax_stage(self.curriculum.stage)
            extra = {
                "stage": jnp.asarray(stage, jnp.int32),
                "weights": self._episode_weights(stage, jax.random.fold_in(key, 3)),
            }
        self.carry = {
            "cars": cars,
            "obs": obs,
            "ret": jnp.zeros(jx.cars),
            "sac": self.sac.init(jax.random.fold_in(key, 1)),
            "replay": Replay.empty(self.capacity, env.obs_size, m is not None),
            "next": jnp.zeros((), jnp.int32),
            "size": jnp.zeros((), jnp.int32),
            "key": jax.random.fold_in(key, 2),
            **extra,
        }
        if m is not None:  # each car's memory, emptied as its episode starts ("first")
            shape = (jx.cars, m.units)
            self.carry |= {"h": jnp.zeros(shape), "c": jnp.zeros(shape)}
            self.carry["first"] = jnp.ones(jx.cars, bool)
        self._call = jax.jit(self._iteration, donate_argnums=0)
        if (folder / "checkpoint" / "trainer.json").exists():
            self._resume()
            if self.curriculum is not None:
                self.curriculum.stage = int(self.carry["stage"])
        elif s.init_from is not None:
            self._warm_start(s.init_from)

    def _episode_weights(self, stage: jax.Array | int, key: jax.Array) -> jax.Array:
        """Reward weights for every car starting an episode at a curriculum stage, (cars, T);
        the run's own until weights are sampled."""
        n = self.env.n
        base = jnp.broadcast_to(self.base, (n, self.base.shape[0]))
        if self.curriculum is None:
            return base
        s = self.settings
        drawn = generalist.sample_weights(s.generalist, s.sac.gamma, key, n)
        return jnp.where(jnp.asarray(stage) >= generalist.SAMPLED, drawn, base)

    # --- the compiled part ---

    def _iteration(self, carry: dict[str, Any]) -> tuple[dict[str, Any], jax.Array]:
        """`steps_per_call` env steps, then their updates. Returns the new carry and sums of
        (episodes, laps, crashes, returns, loss, q, entropy) for the log."""
        s, env, sac = self.settings, self.env, self.sac
        n, capacity, batch, m = env.n, self.capacity, s.sac.batch_size, self.memory
        ready_at = max(s.sac.learning_starts, batch, n * m.sequence if m else 0)
        base = jnp.broadcast_to(self.base, (n, self.base.shape[0]))
        stage = carry.get("stage", jnp.zeros((), jnp.int32))
        relabelling = (stage >= generalist.SAMPLED) & (s.generalist.relabel_share > 0)

        def drive(carry: dict[str, Any], _: None) -> tuple[dict[str, Any], jax.Array]:
            key, k1, k2, k3, k4 = jax.random.split(carry["key"], 5)
            obs = carry["obs"]
            weights = carry.get("weights", base)
            grip = carry["cars"].grip
            ctx = env.contexts(weights, grip)
            if m is not None:  # the memory reads the step, and the driver its belief
                memory = carry["sac"].memory
                empty = carry["first"][:, None]
                h, c = mem.step(
                    memory,
                    jnp.where(empty, 0.0, carry["h"]),
                    jnp.where(empty, 0.0, carry["c"]),
                    jnp.concatenate([obs, ctx], axis=1),
                )
                x = jnp.concatenate([obs, mem.belief(memory, h), ctx], axis=1)
            else:
                x = jnp.concatenate([obs, ctx], axis=1)
            ready = carry["size"] >= ready_at
            a = jnp.where(
                ready,
                sac.policy(carry["sac"].actor, x, k1)[0],
                jax.random.uniform(k2, (n, 3), minval=-1.0, maxval=1.0),
            )
            hb = jnp.maximum(a[:, 2], 0) if s.sac.handbrake_rest == "off" else (a[:, 2] + 1) / 2
            cars, out = env.step(carry["cars"], a.at[:, 2].set(hb), k3)
            done = out.terminated | out.truncated
            rows = (carry["next"] + jnp.arange(n)) % capacity
            replay = carry["replay"]
            replay = {
                "obs": replay["obs"].at[rows].set(obs),
                "next_obs": replay["next_obs"]
                .at[rows]
                .set(jnp.where(done[:, None], out.final_obs, out.obs)),
                "action": replay["action"].at[rows].set(a),
                "terms": replay["terms"].at[rows].set(out.terms.astype(jnp.float32)),
                "weights": replay["weights"].at[rows].set(weights),
                "grip": replay["grip"].at[rows].set(grip),
                "terminated": replay["terminated"].at[rows].set(out.terminated),
            }
            if m is not None:
                replay["first"] = carry["replay"]["first"].at[rows].set(carry["first"])
                replay["truth"] = carry["replay"]["truth"].at[rows].set(truths(carry["cars"]))
            ret = carry["ret"] + generalist.combine(out.terms, weights)
            crashed = (out.end == End.CRASH) | (out.end == End.SPIN) | (out.end == End.STALL)
            stats = jnp.stack(
                [
                    done.sum(),
                    jnp.where(done, out.episode_laps, 0.0).sum(),
                    (crashed & done).sum(),
                    jnp.where(done, ret, 0.0).sum(),
                ]
            )
            carry = {
                **carry,
                "cars": cars,
                "obs": out.obs,
                "ret": jnp.where(done, 0.0, ret),
                "replay": replay,
                "next": (carry["next"] + n) % capacity,
                "size": jnp.minimum(carry["size"] + n, capacity),
                "key": key,
            }
            if m is not None:
                carry |= {"h": h, "c": c, "first": done}
            if "weights" in carry:  # cars starting over draw their next episode's weights
                fresh = self._episode_weights(stage, k4)
                carry["weights"] = jnp.where(done[:, None], fresh, weights)
            return carry, stats

        steps = s.jax.steps_per_call  # type: ignore[union-attr]
        carry, driven = jax.lax.scan(drive, carry, None, steps)

        def learn(state_key: tuple[Any, jax.Array], _: None) -> tuple[Any, jax.Array]:
            state, key = state_key
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            i = jax.random.randint(k1, (batch,), 0, carry["size"])
            r = carry["replay"]
            # a share of the rows learn under fresh weights (Curriculum.relabel); NaN keeps
            # the ones they were driven with
            g = s.generalist
            fresh = relabelling & (jax.random.uniform(k3, (batch,)) < g.relabel_share)
            drawn = generalist.sample_weights(g, s.sac.gamma, k4, batch)
            new = jnp.where(fresh[:, None], drawn, jnp.nan)
            reward, ctx = generalist.relabel(
                env.contexts(r["weights"][i], r["grip"][i]), r["terms"][i], new
            )
            b = Batch(
                jnp.concatenate([r["obs"][i], ctx], axis=1),
                r["action"][i],
                reward * s.sac.reward_scale,
                jnp.concatenate([r["next_obs"][i], ctx], axis=1),
                r["terminated"][i],
            )
            state, stats = sac.update(state, b, k2)
            return (state, key), stats

        def learn_stretches(state_key: tuple[Any, jax.Array], _: None) -> tuple[Any, jax.Array]:
            """`learn` for a driver with memory: stretches of one car's consecutive steps."""
            assert m is not None
            state, key = state_key
            key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
            count = batch // (m.sequence - m.burn_in) or 1
            rows_held, filled = capacity // n, carry["size"] // n
            # the oldest step still held; a stretch never runs past the newest
            oldest = jnp.where(carry["size"] >= capacity, carry["next"] // n, 0)
            t0 = oldest + jax.random.randint(k1, (count,), 0, filled - m.sequence + 1)
            car = jax.random.randint(k5, (count,), 0, n)
            i = ((t0[:, None] + jnp.arange(m.sequence)) % rows_held) * n + car[:, None]
            r = carry["replay"]
            # relabelled stretches keep one set of weights all along
            g = s.generalist
            fresh = relabelling & (jax.random.uniform(k3, (count,)) < g.relabel_share)
            drawn = generalist.sample_weights(g, s.sac.gamma, k4, count)
            new = jnp.where(fresh[:, None], drawn, jnp.nan)
            new = jnp.broadcast_to(new[:, None], (count, m.sequence, new.shape[-1]))
            flat = i.reshape(-1)
            reward, ctx = generalist.relabel(
                env.contexts(r["weights"][flat], r["grip"][flat]),
                r["terms"][flat],
                new.reshape(-1, new.shape[-1]),
            )
            shape = (count, m.sequence)
            b = Stretches(
                r["obs"][i],
                ctx.reshape(*shape, -1),
                r["action"][i],
                (reward * s.sac.reward_scale).reshape(shape),
                r["next_obs"][i],
                r["terminated"][i],
                r["first"][i],
                r["truth"][i],
            )
            state, stats = sac.update_stretches(state, b, k2)
            return (state, key), stats

        def train(carry: dict[str, Any]) -> tuple[dict[str, Any], jax.Array]:
            (state, key), stats = jax.lax.scan(
                learn if m is None else learn_stretches,
                (carry["sac"], carry["key"]),
                None,
                self.updates_per_call,
            )
            return {**carry, "sac": state, "key": key}, stats.mean(axis=0)

        def wait(carry: dict[str, Any]) -> tuple[dict[str, Any], jax.Array]:
            return carry, jnp.full(len(self.learned_names), jnp.nan)

        carry, learned = jax.lax.cond(carry["size"] >= ready_at, train, wait, carry)
        return carry, jnp.concatenate([driven.sum(axis=0), learned])

    # --- the loop ---

    def run(self) -> None:
        s = self.settings
        per_call = self.env.n * s.jax.steps_per_call  # type: ignore[union-attr]
        sums, started, started_at = np.zeros(4), time.perf_counter(), self.transitions
        learned = np.full(len(self.learned_names), np.nan)
        while self.transitions < s.transitions:
            self.carry, out = self._call(self.carry)
            out = np.asarray(out)
            sums += out[:4]
            if not np.isnan(out[4]):
                learned = out[4:]
                self.updates += self.updates_per_call
            self.transitions += per_call
            self.episodes += int(out[0])
            if self.transitions >= self.next_log:
                ended = max(sums[0], 1)
                alpha = float(jnp.exp(self.carry["sac"].log_alpha))
                row = {
                    "transitions": self.transitions,
                    "updates": self.updates,
                    **({"stage": self.curriculum.stage} if self.curriculum else {}),
                    "epsilon": 0.0,
                    "per_second": round(
                        (self.transitions - started_at) / (time.perf_counter() - started)
                    ),
                    "episodes": self.episodes,
                    "return": round(sums[3] / ended, 4),
                    "laps": round(sums[1] / ended, 4),
                    "crash": round(sums[2] / ended, 4),
                    **{
                        k: round(float(v), 4)
                        for k, v in zip(self.learned_names, learned, strict=True)
                    },
                    "alpha": round(alpha, 4),
                }
                self._write("train.csv", row)
                log.info(" ".join(f"{k}={v}" for k, v in row.items()))
                sums[:] = 0
                while self.next_log <= self.transitions:
                    self.next_log += s.log_every
            if self.transitions >= self.next_eval:
                self._evaluate()
                while self.next_eval <= self.transitions:
                    self.next_eval += s.eval_every
            if self.transitions >= self.next_checkpoint:
                self.checkpoint()
                while self.next_checkpoint <= self.transitions:
                    self.next_checkpoint += s.checkpoint_every
        self.checkpoint()

    def _evaluate(self) -> None:
        s = self.settings
        self.player.actor.set_weights(keras_weights(self.carry["sac"].actor))
        memory = self.carry["sac"].memory
        player: Any = self.player
        if memory is not None:
            player = Remembering(self.player, mem.numpy_params(memory))
        recorder = EvalRecorder() if s.keep_episodes else None
        env = s.env if s.eval_seconds is None else s.env.replace(episode_seconds=s.eval_seconds)
        result = evaluate(
            player, self.car, self.eval_tracks, env, s.eval_cars, s.seed, recorder=recorder
        )
        assert result is not None  # nothing stops it
        if recorder is not None:
            recorder.save(self.folder / "episodes" / f"{self.transitions}.npz")
        row = {"transitions": self.transitions, **result.as_row()}
        self._write("eval.csv", row)
        log.info("eval at %d: %s", self.transitions, result.as_row())
        if result.laps > self.best:
            self.best = result.laps
            self._save_policy("best.keras")
        # the fewest crashes, laps breaking ties: the driver to pick when crashing matters most
        safety = (-result.crash_rate, result.laps)
        if safety > self.safest:
            self.safest = safety
            self._save_policy("safest.keras")
        # a generalist is scored at the run's own weights, like the Keras trainer's
        if self.curriculum is not None and self.curriculum.advance(result.laps):
            self.curriculum.stage = generalist.jax_stage(self.curriculum.stage)
            self.carry = {**self.carry, "stage": jnp.asarray(self.curriculum.stage, jnp.int32)}
            log.info("curriculum: on to stage %d, %s", self.curriculum.stage, self.curriculum.name)

    def _save_policy(self, name: str) -> None:
        """The actor, and beside it the memory it drives with (agents/memory.py)."""
        path = self.folder / name
        self.player.save_policy(path)
        memory = self.carry["sac"].memory
        if memory is not None:
            np.savez(memory_path(path), **mem.numpy_params(memory))  # type: ignore[arg-type]

    # --- saving ---

    def _saved(self) -> dict[str, Any]:
        """What a checkpoint keeps: the agent and the cars, not the replay buffer."""
        return {k: v for k, v in self.carry.items() if k != "replay"}

    def checkpoint(self) -> None:
        final, new, old = (
            self.folder / n for n in ("checkpoint", "checkpoint.new", "checkpoint.old")
        )
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        saved = self._saved()
        saved["key"] = jax.random.key_data(saved["key"])
        leaves = [np.asarray(v) for v in jax.tree.leaves(saved)]
        np.savez(new / "state.npz", *leaves)
        counters = {
            "transitions": self.transitions,
            "updates": self.updates,
            "episodes": self.episodes,
            "best": self.best,
            "safest": list(self.safest),
            "next_eval": self.next_eval,
            "next_checkpoint": self.next_checkpoint,
            "next_log": self.next_log,
        }
        (new / "trainer.json").write_text(json.dumps(counters))
        if final.exists():
            shutil.rmtree(old, ignore_errors=True)
            final.rename(old)
        new.rename(final)
        shutil.rmtree(old, ignore_errors=True)

    def _resume(self) -> None:
        folder = self.folder / "checkpoint"
        like = self._saved()
        like["key"] = jax.random.key_data(like["key"])
        leaves = [jnp.asarray(a) for a in widened(self._leaves(folder), like)]
        loaded = jax.tree.unflatten(jax.tree.structure(like), leaves)
        loaded["key"] = jax.random.wrap_key_data(loaded["key"])
        # the replay starts empty again: it refills before learning resumes
        self.carry = {**self.carry, **loaded, "next": jnp.zeros((), jnp.int32),
                      "size": jnp.zeros((), jnp.int32)}  # fmt: skip
        counters = json.loads((folder / "trainer.json").read_text())
        for k, v in counters.items():
            setattr(self, k, v)
        self.safest = (float(self.safest[0]), float(self.safest[1]))
        log.info("resumed %s at %d transitions", self.folder, self.transitions)

    @staticmethod
    def _leaves(folder: Path) -> list[np.ndarray]:
        with np.load(folder / "state.npz") as data:
            return [data[f"arr_{i}"] for i in range(len(data.files))]

    def _warm_start(self, name: str) -> None:
        """The networks and alpha of the run `name` (this trainer's, or the Keras one's, or
        just its best actor), with fresh optimisers, counters and replay."""
        folder = init_run(name)
        st = cast(State, self.carry["sac"])
        checkpoint = folder / "checkpoint"
        if (checkpoint / "state.npz").exists():  # a JAX run; its cars may differ, not its agent
            like = self._saved()
            like["key"] = jax.random.key_data(like["key"])
            leaves = widened(self._leaves(checkpoint), like)
            source = jax.tree.unflatten(jax.tree.structure(like), leaves)["sac"]
            fresh = jax.tree.leaves((st.actor, st.critics, st.targets, st.log_alpha))
            saved = jax.tree.leaves(
                (source.actor, source.critics, source.targets, source.log_alpha)
            )
            weights = jax.tree.unflatten(
                jax.tree.structure((st.actor, st.critics, st.targets, st.log_alpha)),
                [jnp.asarray(a) for a in fit(saved, [np.asarray(f) for f in fresh])],
            )
            actor, critics, targets, log_alpha = weights
        elif (checkpoint / "actor.weights.h5").exists():  # a Keras SAC run
            player = self.player
            player.warm_start(checkpoint)
            actor = from_keras(player.actor.get_weights(), st.actor)
            critics = tuple(
                from_keras(n.get_weights(), p)
                for n, p in zip(player.critics, st.critics, strict=True)
            )
            targets = tuple(
                from_keras(n.get_weights(), p)
                for n, p in zip(player.targets, st.targets, strict=True)
            )
            log_alpha = jnp.asarray(player.log_alpha.numpy())
        elif (folder / "best.keras").exists():
            self.player.load_policy(folder / "best.keras")
            actor = from_keras(self.player.actor.get_weights(), st.actor)
            critics, targets, log_alpha = st.critics, st.targets, st.log_alpha
        else:
            raise SettingsError(f"init_from: {name!r} has no SAC to start from")
        self.carry["sac"] = st._replace(
            actor=actor, critics=critics, targets=targets, log_alpha=log_alpha
        )
        log.info("starting from the networks of %s", name)

    def _write(self, name: str, row: dict[str, Any]) -> None:
        path = self.folder / name
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
