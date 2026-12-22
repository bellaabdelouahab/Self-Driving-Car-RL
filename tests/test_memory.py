"""The driver's memory: the same network on the GPU and in the app, and a run that trains one."""

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.drivers.memory import MemorySettings, Remembering, memory_path  # noqa: E402
from sdc.gpu import memory as mem  # noqa: E402

FEELS = slice(2, 6)


def params():
    return mem.init(jax.random.key(0), 4, 8)


def test_the_app_remembers_as_the_gpu_does():
    learner = mem.MemoryLearner(MemorySettings(units=8), FEELS)
    p, rng = params(), np.random.default_rng(0)
    obs = rng.normal(size=(4, 6, 7)).astype(np.float32)
    first = np.zeros((4, 6), bool)
    first[2, 3] = True  # car 2 starts over midway
    gpu = np.asarray(mem.guess_along(p, jnp.asarray(obs[..., FEELS]), jnp.asarray(first)))
    app = Remembering(Echo(), learner.for_the_app(p))
    for t in range(6):
        app.forget(first[:, t]) if t else None
        assert app.feel(obs[:, t], np.zeros((4, 2))) == pytest.approx(gpu[:, t], abs=1e-5)


def test_the_memory_learns_to_guess():
    """Cars whose speed answers the throttle more or less than it should."""
    learner = mem.MemoryLearner(MemorySettings(units=16, sequence=12, burn_in=4), slice(0, 2))
    p, opt = learner.init(jax.random.key(0))
    update, rng = jax.jit(learner.update), np.random.default_rng(0)
    errors = []
    for _ in range(300):
        gain = rng.uniform(-0.5, 0.5, 32)
        throttle = rng.uniform(0, 0.25, (32, 12))
        obs = np.stack([throttle, throttle * (1 + gain[:, None])], axis=2).astype(np.float32)
        right = np.zeros((32, 12, 5), np.float32)
        right[..., 4] = gain[:, None]
        p, opt, error = update(p, opt, obs, np.zeros((32, 12), bool), right)
        errors.append(float(error))
    assert np.mean(errors[-20:]) < 0.3 * np.mean(errors[:20])


def test_stretches_are_one_car_in_order():
    learner = mem.MemoryLearner(MemorySettings(sequence=5, burn_in=1, stretches=200), FEELS)
    # 3 cars, room for 10 steps, full, the oldest at step 7: ages 0..9 start there
    rows = np.asarray(learner.rows(jax.random.key(0), 3, jnp.asarray(7), jnp.asarray(10), 10))
    assert (rows % 3 == rows[:, :1] % 3).all()
    age = (rows // 3 - 7) % 10
    assert (np.diff(age, axis=1) == 1).all() and age.min() == 0 and age.max() == 9


class Echo:
    """A driver that hands back what it was given."""

    def choose_action(self, obs, context, deterministic=False):
        return obs

    def to_controls(self, action):
        return action


def test_the_driver_gets_the_guesses_and_forgets_on_request():
    r = Remembering(Echo(), mem.MemoryLearner(MemorySettings(units=8), FEELS).for_the_app(params()))
    obs, ctx = np.ones((2, 7)), np.zeros((2, 2))
    first = r.choose_action(obs, ctx)
    assert first.shape == (2, 7 + 5)  # the observation, then the guesses
    second = r.choose_action(obs, ctx)
    assert not np.allclose(first[:, 7:], second[:, 7:])  # it remembers the first step
    r.forget(np.array([True, False]))
    third = r.choose_action(obs, ctx)
    assert third[0, 7:] == pytest.approx(first[0, 7:])  # car 0 starts again from empty
    assert not np.allclose(third[1, 7:], first[1, 7:])


def test_trains_a_driver_with_memory_the_app_can_drive(tmp_path) -> None:
    from sdc.drivers.load import load_player
    from sdc.gpu.trainer import GpuTrainer
    from sdc.simulator.car import Car
    from sdc.simulator.env import BatchedEnv
    from sdc.simulator.random_tracks import TrackPool
    from sdc.training.settings import TrainSettings

    with open("experiments/drift.json") as f:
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
        memory=MemorySettings(units=16, sequence=12, burn_in=4, stretches=8),
    )
    GpuTrainer(tmp_path / "run", s).run()
    best = tmp_path / "run" / "best.keras"
    assert best.exists() and memory_path(best).exists()
    assert "guess_error" in (tmp_path / "run" / "train.csv").read_text().splitlines()[0]
    env = BatchedEnv(Car.builtin(s.car), TrackPool(1, seed=5).tracks[0], s.env.replace(cars=3))
    player = load_player(best, env.obs_size, env.context_size, s.sac)
    assert isinstance(player, Remembering)
    obs = env.reset()
    for _ in range(3):
        out = env.step(
            player.to_controls(player.choose_action(obs, env.context, deterministic=True))
        )
        player.forget(out.terminated | out.truncated)
        obs = out.obs
    again = GpuTrainer(tmp_path / "run")  # resumes, memory and all
    assert again.transitions >= 3_000 and "memory" in again.carry
