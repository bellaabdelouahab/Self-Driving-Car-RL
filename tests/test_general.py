import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.general import tasks  # noqa: E402
from sdc.general.learner import Learner, LearnerSettings, Seen  # noqa: E402
from sdc.gpu.env import GpuEnv  # noqa: E402
from sdc.simulator.car import Car  # noqa: E402
from sdc.simulator.random_tracks import TrackPool  # noqa: E402
from sdc.simulator.settings import EnvSettings  # noqa: E402

SMALL = LearnerSettings(spread_starts=False, batch=32, warm_up=100, hidden=(16,), looks=2)
REMEMBERS = SMALL.replace(looks=1, memory=8, stretch=8, lead_in=4)


def car() -> tasks.Cars:
    return tasks.Cars(GpuEnv(Car.builtin("red"), TrackPool(1, seed=0).tracks, EnvSettings(), 8))


@pytest.mark.parametrize(
    "make", [lambda: tasks.Pendulum(8), lambda: tasks.BlindPendulum(8), lambda: tasks.Drone(8)]
)
@pytest.mark.parametrize("settings", [SMALL, REMEMBERS])
def test_the_same_learner_runs_on_every_task(make, settings) -> None:
    results = Learner(make(), settings).run(400, tests=2)
    assert len(results) == 2 and all(np.isfinite(r["reward"]) for r in results)


def test_it_drives_the_car_too() -> None:
    results = Learner(car(), REMEMBERS).run(400, tests=1)
    assert np.isfinite(results[0]["reward"])


def test_running_mean_and_spread_match_numpy() -> None:
    x = np.random.default_rng(0).normal(3, 5, (300, 2)).astype(np.float32)
    seen = Seen.start(2)
    for part in np.split(x, 3):
        seen = Seen.add(seen, jnp.asarray(part))
    assert np.asarray(seen[0]) == pytest.approx(x.mean(0), rel=1e-3)
    assert np.asarray(seen[1]) == pytest.approx(x.var(0), rel=1e-3)


def test_a_new_try_forgets_the_last_one() -> None:
    task = tasks.Pendulum(4)
    task.max_steps = 3
    learner = Learner(task, SMALL)
    c = learner.start(jax.random.key(0))
    for k in range(3):
        c, _ = learner._play(c, None)
        same = bool((c["looks"][:, 0] == c["looks"][:, 1]).all())
        assert same == (k == 2)  # the third step ends the try, both looks show the new start


def test_the_drone_can_be_held_and_dropped() -> None:
    task = tasks.Drone(4)
    state, _ = task.reset(jax.random.key(0))
    ended = np.zeros(4, bool)
    for k in range(60):  # with the rotors off it falls to the edge of the room
        state, out = task.step(state, -jnp.ones((4, 2)), jax.random.key(k))
        ended |= np.asarray(out.failed)
    assert ended.all()


def test_the_memory_in_a_batch_is_the_one_it_had_while_playing() -> None:
    """Going over a stretch again gives what it remembered then, across the end of a try."""
    task = tasks.Drone(4)
    task.max_steps = 9
    learner = Learner(task, REMEMBERS)
    assert learner.memory is not None
    c = learner.start(jax.random.key(0))
    seen, held = c["seen"], []
    for _ in range(14):
        c, _ = learner._play({**c, "seen": seen}, None)  # its inputs measured the same way
        held.append(c["replay"]["h"][(c["at"] - 1) % learner.kept])
    r = {k: v[:14].swapaxes(0, 1) for k, v in c["replay"].items()}
    now = (c["lstm"], c["lstm_opt"])
    x, x_next = Seen.scale(seen, r["x"][:, :, 0]), Seen.scale(seen, r["x_next"])
    _, h, h_next = learner.memory.learn(now, (r["h"][:, 0], r["c"][:, 0]), x, x_next, r["first"], 0)
    # what it held before a step is what it held after the one before, unless a try began
    kept = ~np.asarray(r["first"][:, 1:])
    assert not kept.all()
    assert np.asarray(r["h"][:, 1:])[kept] == pytest.approx(np.asarray(h[:, :-1])[kept], abs=2e-3)
    assert np.asarray(h_next[:, :-1])[kept] == pytest.approx(np.asarray(h[:, 1:])[kept], abs=2e-3)


def test_tries_can_begin_all_along_their_time() -> None:
    task = tasks.Pendulum(200)
    _, ages = Learner(task, SMALL.replace(spread_starts=True)).start(jax.random.key(0))["state"]
    assert int(ages.min()) < 20 < 180 < int(ages.max())


@pytest.mark.parametrize("make", [lambda: tasks.BlindPendulum(8), lambda: tasks.Drone(8), car])
def test_what_it_sees_next_is_what_it_then_sees(make) -> None:
    """Unless the try ended, the last thing a step shows is what the next step starts from."""
    task = make()
    state, _ = task.reset(jax.random.key(0))
    step, compared = jax.jit(task.step), 0
    for i in range(20):
        state, out = step(state, jnp.full((task.copies, task.actions), 0.2), jax.random.key(i))
        on = ~np.asarray(out.failed | out.out_of_time)
        compared += on.sum()
        assert np.array_equal(np.asarray(out.last_obs)[on], np.asarray(out.obs)[on])
    assert compared > 20
