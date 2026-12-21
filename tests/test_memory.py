"""The driver's memory: the same network on the GPU and in the app, and a run that trains one."""

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.agents.memory import Remembering, belief_of, lstm_step, memory_path  # noqa: E402
from sdc.jax.agents import memory as mem  # noqa: E402


def params(units=8, inputs=5, belief=3):
    p = mem.init_memory(jax.random.key(0), inputs, units, belief)
    # a belief that isn't all zeros, as a trained one
    p["belief_w"] = jax.random.normal(jax.random.key(1), p["belief_w"].shape) * 0.5
    return p


def test_the_app_remembers_as_the_gpu_does():
    p, rng = params(), np.random.default_rng(0)
    x = rng.normal(size=(4, 6, 5)).astype(np.float32)
    first = np.zeros((4, 6), bool)
    first[:, 0] = True
    first[2, 3] = True  # car 2 starts over midway
    hs, _ = mem.unroll(p, jnp.asarray(x), jnp.asarray(first))
    q = mem.numpy_params(p)
    h = c = np.zeros((4, 8))
    for t in range(6):
        h, c = np.where(first[:, t, None], 0, h), np.where(first[:, t, None], 0, c)
        h, c = lstm_step(q, h, c, x[:, t])
        assert np.asarray(hs[:, t]) == pytest.approx(h, abs=1e-5)
    assert np.asarray(mem.belief(p, hs[:, -1])) == pytest.approx(belief_of(q, h), abs=1e-5)


def test_a_new_memory_starts_with_no_belief():
    p = mem.init_memory(jax.random.key(0), 5, 8, 3)
    hs, _ = mem.unroll(p, jnp.ones((2, 4, 5)), jnp.zeros((2, 4), bool))
    assert (np.asarray(mem.belief(p, hs)) == 0).all()  # so it drives as one without memory


class Echo:
    """A driver that hands back what it was given."""

    def act(self, obs, context, deterministic=False):
        return obs

    def env_actions(self, action):
        return action


def test_remembering_feeds_the_belief_and_forgets_on_request():
    q = mem.numpy_params(params(inputs=3 + 2))
    r = Remembering(Echo(), q)
    obs, ctx = np.ones((2, 3)), np.zeros((2, 2))
    first = r.act(obs, ctx)
    assert first.shape == (2, 3 + 3)  # the observation, then the belief
    second = r.act(obs, ctx)
    assert not np.allclose(first[:, 3:], second[:, 3:])  # it remembers the first step
    r.forget(np.array([True, False]))
    third = r.act(obs, ctx)
    assert third[0, 3:] == pytest.approx(first[0, 3:])  # car 0 starts again from empty
    assert not np.allclose(third[1, 3:], first[1, 3:])


def test_trains_a_driver_with_memory_the_app_can_drive(tmp_path) -> None:
    from sdc.agents.memory import MemorySettings
    from sdc.agents.policy import load_player
    from sdc.jax.training.trainer import JaxTrainer
    from sdc.sim.car import Car
    from sdc.sim.env import BatchedEnv
    from sdc.sim.track_gen import TrackPool
    from sdc.training.trainer import TrainSettings

    with open("experiments/jax/drift_gpu.json") as f:
        s = TrainSettings.from_dict(json.load(f))
    s = s.replace(
        transitions=3_000,
        train_tracks=2,
        eval_tracks=1,
        eval_cars=1,
        eval_every=1_500,
        checkpoint_every=1_500,
        log_every=1_000,
        eval_seconds=2.0,
        jax=s.jax.replace(cars=16, steps_per_call=4),
        sac=s.sac.replace(batch_size=64, replay_size=4_000, learning_starts=500),
        memory=MemorySettings(units=16, belief=4, sequence=12, burn_in=4, stretches=8),
    )
    JaxTrainer(tmp_path / "run", s).run()
    best = tmp_path / "run" / "best.keras"
    assert best.exists() and memory_path(best).exists()
    assert "guess" in (tmp_path / "run" / "train.csv").read_text().splitlines()[0]
    env = BatchedEnv(Car.builtin(s.car), TrackPool(1, seed=5).tracks[0], s.env.replace(cars=3))
    player = load_player(best, env.obs_size, env.context_size, s.sac)
    assert isinstance(player, Remembering)
    obs = env.reset()
    for _ in range(3):
        out = env.step(player.env_actions(player.act(obs, env.context, deterministic=True)))
        player.forget(out.terminated | out.truncated)
        obs = out.obs
    again = JaxTrainer(tmp_path / "run")  # resumes, memory and all
    assert again.transitions >= 3_000 and again.carry["sac"].memory is not None
