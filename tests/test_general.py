import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.drivers.sac import SACSettings  # noqa: E402
from sdc.general import tasks  # noqa: E402
from sdc.general.learner import Learner, LearnerSettings, Seen  # noqa: E402
from sdc.general.memory import Memory  # noqa: E402
from sdc.gpu.env import GpuEnv  # noqa: E402
from sdc.gpu.sac import SAC, Batch, share_out  # noqa: E402
from sdc.settings import SettingsError  # noqa: E402
from sdc.simulator.car import Car  # noqa: E402
from sdc.simulator.random_tracks import TrackPool  # noqa: E402
from sdc.simulator.settings import EnvSettings  # noqa: E402

SMALL = LearnerSettings(spread_starts=False, batch=32, warm_up=100, hidden=(16,), looks=2)
REMEMBERS = SMALL.replace(looks=1, memory=8, stretch=8, lead_in=4)
ALL_ON = REMEMBERS.replace(unit_weights=True, atoms=21, first_alpha=0.01)


def car() -> tasks.Cars:
    return tasks.Cars(GpuEnv(Car.builtin("red"), TrackPool(1, seed=0).tracks, EnvSettings(), 8))


@pytest.mark.parametrize(
    "make",
    [
        lambda: tasks.Pendulum(8),
        lambda: tasks.BlindPendulum(8),
        lambda: tasks.Drone(8),
        lambda: tasks.Ice(8),
    ],
)
@pytest.mark.parametrize("settings", [SMALL, REMEMBERS, ALL_ON])
def test_the_same_learner_runs_on_every_task(make, settings) -> None:
    results = Learner(make(), settings).run(400, tests=2)
    assert len(results) == 2 and all(np.isfinite(r["reward"]) for r in results)


def test_it_drives_the_car_too() -> None:
    results = Learner(car(), REMEMBERS).run(400, tests=1)
    assert np.isfinite(results[0]["reward"])


def test_a_told_car_senses_its_grip_until_the_end_of_a_drive() -> None:
    task = tasks.Cars(car().env, told=True)
    state, obs = task.reset(jax.random.key(0))
    assert obs.shape == (8, task.senses)
    state = state._replace(
        grip=jnp.full(8, 0.6, state.grip.dtype), steps=jnp.full(8, task.max_steps - 1)
    )
    _, out = task.step(state, jnp.zeros((8, 3)), jax.random.key(1))
    assert out.out_of_time.all()
    assert np.asarray(out.last_obs)[:, task.env.obs_size] == pytest.approx(-0.4)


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
    first = (r["h"][:, 0], r["c"][:, 0])
    _, h, h_next = learner.memory.learn(now, first, {**r, "x": x, "x_next": x_next}, 0)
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


def test_moving_chances_to_the_atoms_keeps_their_mean() -> None:
    atoms = jnp.linspace(-5, 5, 101)
    chances = jax.nn.softmax(jax.random.normal(jax.random.key(0), (6, 101)))
    values = 0.3 + 0.7 * atoms + jnp.zeros((6, 1))
    moved = share_out(values, chances, atoms)
    assert np.asarray(moved.sum(1)) == pytest.approx(np.ones(6), abs=1e-5)
    assert np.asarray(moved @ atoms) == pytest.approx(
        np.asarray((values * chances).sum(1)), abs=1e-4
    )
    assert np.asarray(share_out(values + 90, chances, atoms))[:, -1] == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("change", [{}, {"unit_weights": True}, {"atoms": 101}])
def test_the_critics_find_a_known_value(change) -> None:
    """Reward 1 for the action 0.5 and less further away, one step long."""
    settings = SACSettings(batch_size=256, hidden=(32, 32), learning_rate=3e-3, initial_alpha=0.01)
    sac = SAC(2, settings, average_critics=True, controls=1, **change)
    st, update = sac.init(jax.random.key(0)), jax.jit(sac.update)
    for i in range(500):
        k1, k2, k3 = jax.random.split(jax.random.key(i), 3)
        x = jax.random.normal(k1, (256, 2))
        a = jax.random.uniform(k2, (256, 1), minval=-1, maxval=1)
        st, _ = update(st, Batch(x, a, 1 - (a[:, 0] - 0.5) ** 2, x, jnp.ones(256)), k3)
    x = jax.random.normal(jax.random.key(9), (64, 2))
    guess = np.asarray(sac._q(st.critics, x, jnp.full((64, 1), -0.5)))
    assert guess == pytest.approx(np.zeros(64), abs=0.12)
    assert np.asarray(sac.deterministic(st.actor, x)).mean() == pytest.approx(0.5, abs=0.12)
    if change.get("unit_weights"):
        size = np.linalg.norm(np.asarray(st.critics[0][0]["kernel"]), axis=0)
        assert size == pytest.approx(np.ones(32), abs=1e-4)


def test_a_saved_player_plays_the_same_again(tmp_path) -> None:
    learner = Learner(tasks.BlindPendulum(8), REMEMBERS)
    learner.run(400, tests=1)
    learner.save(tmp_path / "player.npz")
    again = Learner(tasks.BlindPendulum(8), REMEMBERS)
    again.load(tmp_path / "player.npz")
    assert again.test(3) == learner.test(3)
    with pytest.raises(ValueError, match="other settings"):
        Learner(tasks.BlindPendulum(8), REMEMBERS.replace(hidden=(8,))).load(
            tmp_path / "player.npz"
        )


def test_the_model_of_the_world_learns_what_actions_lead_to() -> None:
    """A dot moved by each action, paid for where it is: after some lessons it guesses both, five
    steps ahead, and is not misled by the start of the next try."""
    model = Memory(2, 1, 32, ahead=5)
    c = model.start(jax.random.key(0), 1)
    now, learn = (c["lstm"], c["lstm_opt"]), jax.jit(model.learn, static_argnums=3)

    def stretches(key):
        action = jax.random.uniform(key, (64, 12, 1), minval=-1, maxval=1)
        first = jnp.zeros((64, 12), bool).at[:, 6].set(True)
        moved = jnp.cumsum(action * 0.3, axis=1)
        after = jnp.where(jnp.arange(12)[:, None] >= 6, 3 + moved - moved[:, 5:6], moved)
        before = after - action * 0.3
        last = jnp.concatenate([jnp.zeros((64, 1, 1)), action[:, :-1]], axis=1)
        return {
            "x": jnp.concatenate([before, last], axis=-1),
            "x_next": jnp.concatenate([after, action], axis=-1),
            "action": action, "reward": after[..., 0], "failed": jnp.zeros((64, 12)),
            "first": first,
        }  # fmt: skip

    held = (jnp.zeros((64, 32)), jnp.zeros((64, 32)))
    for i in range(1500):
        now, _, _ = learn(now, held, stretches(jax.random.key(i)), 0)
    r = stretches(jax.random.key(9999))
    _, h, _ = learn(now, held, r, 0)
    guess = model.imagine(now[0], h[:, 0], r["x"][:, 0], r["action"][:, :5].swapaxes(0, 1))
    assert np.asarray(guess[4, :, 0]) == pytest.approx(
        np.asarray(r["x_next"][:, 4, 0] - r["x"][:, 0, 0]), abs=0.2
    )
    assert np.asarray(guess[4, :, 1]) == pytest.approx(np.asarray(r["reward"][:, 4]), abs=0.2)


def test_it_learns_slower_and_slower_until_the_end_of_practice() -> None:
    settings = REMEMBERS.replace(last_rate=0.1, updates_per_batch=1.0)
    learner = Learner(tasks.Pendulum(8), settings, steps=3200)
    rate = learner.sac.learning_rate
    assert float(rate(0)) == pytest.approx(3e-4) and float(rate(100)) == pytest.approx(3e-5)
    learner.run(400, tests=1)
    with pytest.raises(SettingsError):
        SMALL.replace(last_rate=0.0)


def test_the_app_drives_like_the_learner_did(tmp_path) -> None:
    """An exported driver chooses the same actions as the one that was trained."""
    from sdc.drivers.load import load_player
    from sdc.general.export import export
    from sdc.training.settings import TrainSettings

    s = TrainSettings(car="red", transitions=1000, eval_seconds=2.0)
    s.save(tmp_path / "settings.json")
    settings = LearnerSettings(memory=16, hidden=(16, 16), batch=32, warm_up=50)
    learner = Learner(car(), settings)
    learner.run(200, tests=1)
    learner.save(tmp_path / "player.npz")
    export(tmp_path / "player.npz", tmp_path / "settings.json", tmp_path / "run", 16)

    env, c = learner.task.env, learner.carry
    player = load_player(tmp_path / "run" / "best.keras", env.obs_size, env.context_size)
    rng = np.random.default_rng(0)
    held, last = learner.memory.empty(8), jnp.zeros((8, 3))
    for _ in range(5):
        obs = rng.normal(size=(8, env.obs_size)).astype(np.float32)
        x = Seen.scale(c["seen"], jnp.concatenate([obs, last], axis=1))
        held = learner.memory.watch(c["lstm"], held, x)
        last = learner.sac.deterministic(c["average"], jnp.concatenate([x, held["h"]], axis=1))
        action = player.choose_action(obs, np.asarray(env.context), deterministic=True)
        assert action == pytest.approx(np.asarray(last), abs=5e-3)


def test_it_trusts_only_guesses_that_beat_the_average() -> None:
    """Of two numbers, one can be guessed two steps ahead and the other never."""
    model = Memory(3, 1, 8, ahead=4, own_ahead=True)
    happened = jax.random.normal(jax.random.key(0), (4, 50, 20, 2))
    off = jnp.stack([jnp.zeros((4, 50, 20)), happened[..., 1] ** 2 + 0.1], axis=-1)
    off = off.at[2:, ..., 0].set(9.0)
    trust = np.asarray(model.trust(off, happened, jnp.ones((4, 50, 20, 1))))[:, 0, 0]
    assert trust[:, 0] == pytest.approx([1, 1, 1, 0], abs=0.01)
    assert trust[:, 1] == pytest.approx([1, 0, 0, 0], abs=0.01)


def test_grip_decides_how_fast_the_small_car_can_turn() -> None:
    task = tasks.Ice(1)
    zero = jnp.zeros(())
    phases = jnp.zeros(3)
    turning = jnp.array([1.0, 0.0])
    slides = []
    for grip in (1.0, 0.25):
        s = (zero, zero, zero, jnp.asarray(6.0), zero, phases, jnp.asarray(grip))
        s, reward, failed = task.move(s, turning)
        assert not failed and float(reward) == pytest.approx(0.03, abs=0.001)
        slides.append(abs(float(s[4])))
    assert slides[0] == pytest.approx(0, abs=1e-4) and slides[1] > 0.1


def test_seeds_trained_together_learn_the_same_as_alone() -> None:
    settings = REMEMBERS.replace(updates_per_batch=1.0)
    learner = Learner(tasks.Pendulum(8), settings, steps=800)
    together = learner.run_many(800, [0, 1], tests=2)
    alone = learner.run(800, seed=1, tests=2)
    assert [t["steps"] for t in together[1]] == [t["steps"] for t in alone]
    assert [t["reward"] for t in together[1]] == pytest.approx([t["reward"] for t in alone], 1e-3)
