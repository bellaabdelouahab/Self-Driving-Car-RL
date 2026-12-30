"""The JAX simulator against the NumPy reference, and a JAX run from start to best.keras."""

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from sdc.gpu.env import GpuEnv  # noqa: E402
from sdc.gpu.physics import Cars, rear_slip_angle  # noqa: E402
from sdc.gpu.sac import SAC, Batch, keras_weights  # noqa: E402
from sdc.simulator.car import Car  # noqa: E402
from sdc.simulator.car_condition import (  # noqa: E402
    BRAKE_FAILURE,
    HIDDEN,
    NEVER,
    PULL,
    SENSITIVITY,
    onset_steps,
)
from sdc.simulator.env import BatchedEnv  # noqa: E402
from sdc.simulator.lidar import LidarSettings  # noqa: E402
from sdc.simulator.obstacles import ObstacleSettings  # noqa: E402
from sdc.simulator.random_tracks import TrackPool  # noqa: E402
from sdc.simulator.rewards import DriftSettings  # noqa: E402
from sdc.simulator.settings import (  # noqa: E402
    DisturbanceSettings,
    EnvSettings,
    RandomiseSettings,
)
from sdc.simulator.slippery_patches import SurfaceSettings  # noqa: E402

STATE = ("x", "y", "yaw", "vx", "vy", "yaw_rate", "steer", "drive", "slip_f", "slip_r", "wheel")


def as_cars(ref: BatchedEnv, slots: int = 1) -> Cars:
    st = ref.state
    discs = np.tile([1e6, 1e6, 0.0], (ref.n, max(slots, len(ref.discs)), 1))
    discs[:, : len(ref.discs)] = ref.discs
    past = np.zeros((ref.n, 0, ref.frame_size))
    if ref.senses.past:
        past = np.stack(list(ref.senses.past), axis=1)
    return Cars(
        *(jnp.asarray(getattr(st, f), jnp.float32) for f in STATE),
        track=jnp.zeros(ref.n, jnp.int32),
        segment=jnp.asarray(ref.segment, jnp.int32),
        s=jnp.asarray(ref.s, jnp.float32),
        lateral=jnp.asarray(ref.lateral, jnp.float32),
        direction=jnp.asarray(ref.direction, jnp.float32),
        travelled=jnp.asarray(ref.travelled, jnp.float32),
        best=jnp.asarray(ref.best, jnp.float32),
        stall_time=jnp.asarray(ref.stall_time, jnp.float32),
        steps=jnp.asarray(ref.steps, jnp.int32),
        scan=jnp.asarray(ref.senses.scan, jnp.float32),
        controls=jnp.asarray(ref.last_controls, jnp.float32),
        disturb_at=jnp.asarray(ref.condition.fault_at, jnp.int32),
        pull=jnp.asarray(ref.condition.pull, jnp.float32),
        brake_kept=jnp.asarray(ref.condition.brake_kept, jnp.float32),
        gain=jnp.asarray(ref.condition.gain, jnp.float32),
        hidden=jnp.asarray(ref.condition.hidden),
        grip=jnp.asarray(ref.condition.factors[:, 1], jnp.float32),
        discs=jnp.asarray(discs, jnp.float32),
        people=jnp.asarray(np.tile(ref.people, (ref.n, 1, 1)), jnp.float32),
        past=jnp.asarray(past, jnp.float32),
    )


DISTURBED = DisturbanceSettings(
    start=(0.0, 0.05), pull=0.5, brake_failure=0.5, sensitivity=0.5, hidden=0.5
)


def fix_disturbances(ref: BatchedEnv) -> None:
    """A fixed draw: two cars with each kind, from steps 0 to 21; later episodes draw their own."""
    ref.condition.fault_at[:] = NEVER
    for i, kind in enumerate((PULL, BRAKE_FAILURE, SENSITIVITY, HIDDEN)):
        ref.condition.fault_at[2 * i : 2 * i + 2, kind] = [0, 7 * i]
    ref.condition.pull[:] = [0.3, -0.2] * 4
    ref.condition.brake_kept[:] = 0.3
    ref.condition.gain[:] = [[0.6, 1.4], [1.5, 0.7]] * 4
    beams = ref.settings.lidar.beams
    ref.condition.hidden[:] = False
    ref.condition.hidden[6, beams : beams + 3] = True
    ref.condition.hidden[7, ::3] = True


@pytest.mark.parametrize(
    "drift, disturbed, grip, history",
    [
        (False, False, False, 0),
        (True, False, False, 0),
        (False, True, False, 0),
        (True, True, False, 0),
        (True, False, True, 0),
        (True, True, False, 4),
    ],
)
def test_steps_like_the_numpy_env(drift: bool, disturbed: bool, grip: bool, history: int) -> None:
    s = EnvSettings(
        cars=8,
        drift=drift,
        lidar=LidarSettings(noise=0.0),
        surface=SurfaceSettings(patches_per_10m=0.5 if drift else 0.0),
        disturbances=DISTURBED if disturbed else DisturbanceSettings(),
        randomise=RandomiseSettings(grip=(0.5, 1.3)) if grip else RandomiseSettings(),
        history=history,
        drift_reward=DriftSettings(corners_only=grip),
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drifter" if drift else "red")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset(track=track)
    if disturbed:
        fix_disturbances(ref)
    env = GpuEnv(car, [track], s, 8)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    ended = 0
    for k in range(150):  # one step at a time from the reference's state
        a = np.column_stack(
            [rng.uniform(-1, 1, 8), rng.uniform(-0.3, 1, 8), (rng.random(8) < 0.1) * 1.0]
        )
        cars, out = step(as_cars(ref), jnp.asarray(a, jnp.float32), jax.random.key(k))
        r = ref.step(a)
        assert (np.asarray(out.end) == r.end).all()
        live = ~(r.terminated | r.truncated)
        ended += int((~live).sum())
        for name in ("x", "y", "vx", "vy", "yaw_rate"):
            got = np.asarray(getattr(cars, name))[live]
            assert got == pytest.approx(getattr(ref.state, name)[live], abs=2e-3), name
        obs = np.array(out.obs)
        # on a segment boundary float32 can pick the neighbour, whose heading and offset from
        # the centre line differ a little
        boundary = np.asarray(cars.segment) != ref.segment
        f = ref.frame_size
        obs[boundary, f - 2 : f] = r.obs[boundary, f - 2 : f]
        assert obs[live] == pytest.approx(r.obs[live], abs=2e-3)
        assert np.asarray(out.terms) == pytest.approx(r.terms, abs=2e-3)
    assert ended > 0  # the comparison covered crashes too


def test_a_drift_car_and_people_move_like_in_the_numpy_env() -> None:
    """The car whose rear wheels spin on their own, sensors all around it, and people."""
    s = EnvSettings(
        cars=1,
        drift=True,
        feel_wheelspin=True,
        told_road=False,
        lidar=LidarSettings(
            noise=0.0, fov_deg=360, front_share=0.5, wide=True, mount=(0.0, 0.0), max_range=6.0
        ),
        drift_reward=DriftSettings(
            corners_only=True,
            tail_out=True,
            swing_deg_s=200.0,
            slip_over_deg=35.0,
            straight_cost=0.5,
        ),
        obstacles=ObstacleSettings(
            per_10m=1.0, speed=(0.2, 0.35), radius=(0.05, 0.07), crossing=True, clear=1.0
        ),
    )
    track = TrackPool(2, seed=3).tracks[1]
    car = Car.builtin("drift")
    env = GpuEnv(car, [track], s, 1)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    spun = slid = walked = seen = 0.0
    for seed in range(6):
        ref = BatchedEnv(car, track, s, seed=seed)
        ref.reset(track=track)
        for k in range(60):
            a = np.array([[rng.uniform(-0.6, 0.6), rng.uniform(0.2, 1), rng.random() < 0.05]])
            people = ref.people[:, 6].copy()
            cars, out = step(as_cars(ref), jnp.asarray(a, jnp.float32), jax.random.key(k))
            r = ref.step(a)
            assert (np.asarray(out.end) == r.end).all()
            assert np.asarray(out.terms) == pytest.approx(r.terms, abs=3e-3)
            if r.terminated[0]:
                break
            for name in ("x", "y", "vx", "vy", "yaw_rate", "wheel"):
                got = np.asarray(getattr(cars, name))
                assert got == pytest.approx(getattr(ref.state, name), abs=5e-3), name
            assert np.asarray(cars.people)[0] == pytest.approx(ref.people, abs=2e-3)
            assert np.asarray(out.obs)[0, :32] == pytest.approx(r.obs[0, :32], abs=3e-3)
            spun = max(spun, float(ref.state.wheel[0] - ref.state.vx[0]))
            slid = max(slid, float(np.abs(r.terms[0, 4])))
            walked = max(walked, float(np.abs(ref.people[:, 6] - people).max()))
            seen = max(seen, float((ref.senses.scan < 5.9).mean()))
    assert spun > 1 and slid > 0 and walked > 0.005 and seen > 0.5


def test_draws_disturbances() -> None:
    track = TrackPool(2, seed=3).tracks[1]
    s = EnvSettings(disturbances=DISTURBED)
    cars, _ = GpuEnv(Car.builtin(), [track], s, 512).reset(jax.random.key(0))
    at = np.asarray(cars.disturb_at)
    lo, hi = onset_steps(s)
    due = at < NEVER
    assert 0.4 < due.mean() < 0.6 and (at[due] >= lo).all() and (at[due] <= hi).all()
    pull = np.abs(np.asarray(cars.pull))
    assert (pull >= 0.05 - 1e-6).all() and (pull <= 0.25 + 1e-6).all()
    gain = np.asarray(cars.gain)
    assert (gain >= 0.6 - 1e-6).all() and (gain <= 1.5 + 1e-6).all()
    assert not np.allclose(gain[:, 0], gain[:, 1])
    hidden = np.asarray(cars.hidden)
    share = hidden[:, :32].mean(axis=1)
    assert (share >= 0.09).all() and (share <= 0.51).all()
    assert 0.35 < hidden[:, 32].mean() < 0.65 and not hidden[:, 35:].any()
    quiet, _ = GpuEnv(Car.builtin(), [track], EnvSettings(), 4).reset(jax.random.key(0))
    assert (np.asarray(quiet.disturb_at) == NEVER).all()


def test_actor_exports_to_keras() -> None:
    from sdc.drivers.sac import SAC as Player  # noqa: N811
    from sdc.drivers.sac import SACSettings

    agent = SAC(50, SACSettings())
    st = agent.init(jax.random.key(0))
    player = Player(40, 10)
    player.actor.set_weights(keras_weights(st.actor))
    x = np.random.default_rng(0).standard_normal((5, 50)).astype(np.float32)
    keras = player.choose_action(x[:, :40], x[:, 40:], deterministic=True)
    assert keras == pytest.approx(np.asarray(SAC.deterministic(st.actor, x)), abs=1e-5)


def test_trains_and_saves_a_policy(tmp_path) -> None:
    from sdc.gpu.trainer import GpuTrainer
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
        jax=s.jax.replace(cars=16, steps_per_call=4, average_driver=0.9),
        sac=s.sac.replace(batch_size=64, replay_size=4_000, learning_starts=500),
    )
    GpuTrainer(tmp_path / "run", s).run()
    assert (tmp_path / "run" / "best.keras").exists()
    assert len((tmp_path / "run" / "eval.csv").read_text().splitlines()) == 3
    again = GpuTrainer(tmp_path / "run")  # resumes from the checkpoint
    assert again.transitions >= 3_000
    # the averaged driver follows the one that learns, a little behind
    average, now = (jax.tree.leaves(again.carry[k]) for k in ("average", "sac"))
    behind = max(float(np.abs(a - b).max()) for a, b in zip(average, now, strict=False))
    assert 0 < behind < 0.1


def test_learning_rate_decays_to_final() -> None:
    from sdc.drivers.sac import SACSettings

    s = SACSettings(learning_rate=1e-3, hidden=(8,))
    lr = SAC(4, s, final_learning_rate=1e-4, decay_updates=10).learning_rate
    assert callable(lr)
    assert float(lr(0)) == pytest.approx(1e-3)
    assert 1e-4 < float(lr(5)) < 1e-3
    assert float(lr(10)) == pytest.approx(1e-4) and float(lr(50)) == pytest.approx(1e-4)
    assert SAC(4, s).learning_rate == 1e-3


@pytest.mark.parametrize("drift", [False, True])
def test_contexts_match_the_numpy_env(drift: bool) -> None:
    from sdc.training.goals import GeneralistSettings, sample_weights

    s = EnvSettings(cars=6, drift=drift)
    track = TrackPool(1, seed=3).tracks[0]
    car = Car.builtin("drifter" if drift else "red")
    ref = BatchedEnv(car, track, s, seed=1)
    weights = sample_weights(GeneralistSettings(), 0.99, np.random.default_rng(0), 6)
    ref.car_weights[:] = weights
    env = GpuEnv(car, [track], s, 6)
    got = np.asarray(env.contexts(jnp.asarray(weights, jnp.float32)))
    assert got == pytest.approx(ref.context, abs=1e-6)
    base = np.tile(s.rewards.vector(), (6, 1))
    assert np.asarray(env.contexts(jnp.asarray(base))) == pytest.approx(np.asarray(env.context))


def test_a_car_knows_its_random_grip_as_the_numpy_env_tells_it() -> None:
    from sdc.simulator.car_condition import Tuning

    s = EnvSettings(cars=6, drift=True, randomise=RandomiseSettings(grip=(0.5, 1.3)))
    track = TrackPool(1, seed=3).tracks[0]
    car = Car.builtin("drifter")
    ref = BatchedEnv(car, track, s, seed=1)
    ref.reset()
    env = GpuEnv(car, [track], s, 6)
    weights = jnp.asarray(np.tile(s.rewards.vector(), (6, 1)), jnp.float32)
    grip = jnp.asarray(ref.condition.factors[:, 1], jnp.float32)
    assert np.asarray(env.contexts(weights, grip)) == pytest.approx(ref.context, abs=1e-6)
    before = ref.context[:, 3].copy()
    ref.tune(Tuning(grip=0.7))  # changing the tyres in the app tells the driver too
    assert ref.context[:, 3] == pytest.approx(0.7 * (before + 1) - 1)
    # or it isn't told, and has to feel it
    s = s.replace(randomise=s.randomise.replace(told=False))
    ref, env = BatchedEnv(car, track, s, seed=1), GpuEnv(car, [track], s, 6)
    ref.reset()
    assert np.asarray(env.contexts(weights, grip)) == pytest.approx(ref.context, abs=1e-6)
    assert (ref.context[:, 3] == ref.context[0, 3]).all()


def test_relabel_matches_the_numpy_one() -> None:
    from sdc.drivers.base import relabel as numpy_relabel
    from sdc.gpu import goals as generalist
    from sdc.training.goals import GeneralistSettings

    rng = np.random.default_rng(0)
    g = GeneralistSettings(jerk=(0.0, 1.0), g_force=(0.0, 1.0))
    driven = np.asarray(generalist.sample_weights(g, 0.99, jax.random.key(0), 8))
    factor = driven[:, 2] / (driven[:, 3] * 0.01)  # time = crash x (1 - gamma) x factor
    assert (driven >= 0).all() and ((factor >= 1 - 1e-5) & (factor <= 2 + 1e-5)).all()
    context = np.hstack(
        [rng.standard_normal((8, 5)), driven / np.abs(driven).sum(1, keepdims=True)]
    ).astype(np.float32)
    terms = rng.standard_normal((8, 8)).astype(np.float32)
    weights = np.array(generalist.sample_weights(g, 0.99, jax.random.key(1), 8))
    weights[::2] = np.nan  # these keep the weights they were driven with
    want_reward, want_context = numpy_relabel(context, terms, weights)
    reward, ctx = generalist.relabel(jnp.asarray(context), jnp.asarray(terms), jnp.asarray(weights))
    assert np.asarray(reward) == pytest.approx(want_reward, abs=1e-5)
    assert np.asarray(ctx) == pytest.approx(want_context, abs=1e-6)


def test_generalist_trains_advances_and_resumes(tmp_path) -> None:
    from sdc.gpu.trainer import GpuTrainer
    from sdc.training.goals import GeneralistSettings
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
        keep_episodes=False,
        jax=s.jax.replace(cars=16, steps_per_call=4),
        sac=s.sac.replace(batch_size=64, replay_size=4_000, learning_starts=500),
        # any score advances; "drift mixed in" is skipped, the JAX env runs one physics model
        generalist=GeneralistSettings(enabled=True, advance_laps=-1.0),
    )
    trainer = GpuTrainer(tmp_path / "run", s)
    weights = np.asarray(trainer.carry["weights"])
    assert weights == pytest.approx(np.tile(s.env.rewards.vector(), (16, 1)))  # stage "fixed"
    trainer.run()
    assert trainer.curriculum is not None and trainer.curriculum.name == "weights sampled"
    weights = np.asarray(trainer.carry["weights"])
    assert np.ptp(weights[:, 0]) > 0  # cars that started over drew their own weights
    assert (tmp_path / "run" / "best.keras").exists()
    assert len((tmp_path / "run" / "eval.csv").read_text().splitlines()) == 3
    assert "stage" in (tmp_path / "run" / "train.csv").read_text().splitlines()[0]
    again = GpuTrainer(tmp_path / "run")
    assert again.transitions >= 3_000
    assert again.curriculum is not None and again.curriculum.name == "weights sampled"
    assert np.asarray(again.carry["weights"]) == pytest.approx(weights)


def small_jax_run(**kw):
    from sdc.training.settings import TrainSettings

    with open("experiments/drift.json") as f:
        s = TrainSettings.from_dict(json.load(f))
    return s.replace(
        transitions=3_000,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=1,
        jax=s.jax.replace(cars=16, steps_per_call=4),
        sac=s.sac.replace(batch_size=64, replay_size=1_000, learning_starts=64, hidden=(16, 16)),
        **kw,
    )


def first_kernel(key: str) -> bool:
    return key.startswith("['sac']") and key.endswith("[0]['kernel']")


def test_old_checkpoints_resume_and_seed_new_runs(tmp_path, monkeypatch) -> None:
    """A checkpoint from before the comfort terms (2 fewer context columns) resumes with
    the same outputs, and new runs start from it or from a Keras run."""
    from sdc.drivers.sac import SAC as Player  # noqa: N811
    from sdc.gpu.sac import mlp
    from sdc.gpu.saving import read_arrays, saved_part
    from sdc.gpu.trainer import GpuTrainer
    from sdc.paths import runs_dir

    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path / "data"))
    s = small_jax_run()
    old = GpuTrainer(runs_dir() / "old", s)
    old.carry, _ = old._call(old.carry)  # learns, so the Adam moments aren't 0
    old.checkpoint()
    n_obs, ctx = old.env.obs_size, old.env.context_size
    cut = slice(n_obs + ctx - 2, n_obs + ctx)  # the new weight slots, before a critic's action

    # make it a checkpoint of the old code: no rows for the new context columns
    like = saved_part(old.carry)
    paths = jax.tree_util.tree_flatten_with_path(like)[0]
    leaves = read_arrays(runs_dir() / "old" / "checkpoint")
    narrow = []
    for (path, _), leaf in zip(paths, leaves, strict=True):
        if first_kernel(jax.tree_util.keystr(path)):
            leaf = np.delete(leaf, np.arange(cut.start, cut.stop), axis=0)
        narrow.append(leaf)
    np.savez(runs_dir() / "old" / "checkpoint" / "state.npz", *narrow)
    narrow_sac = jax.tree.unflatten(jax.tree.structure(like), narrow)["sac"]

    resumed = GpuTrainer(runs_dir() / "old")
    st = resumed.carry["sac"]
    x_old = np.random.default_rng(0).normal(size=(6, n_obs + ctx - 2)).astype(np.float32)
    x_new = np.insert(x_old, [n_obs + ctx - 2] * 2, 0.0, axis=1)  # the env's new zeros
    a = np.random.default_rng(1).uniform(-1, 1, (6, 3)).astype(np.float32)
    assert np.asarray(mlp(st.actor, x_new)) == pytest.approx(
        np.asarray(mlp(narrow_sac.actor, x_old)), abs=1e-5
    )
    xa_old, xa_new = np.hstack([x_old, a]), np.hstack([x_new, a])
    before_nets = narrow_sac.critics + narrow_sac.targets
    for new, before in zip(st.critics + st.targets, before_nets, strict=True):
        assert np.asarray(mlp(new, xa_new)) == pytest.approx(
            np.asarray(mlp(before, xa_old)), abs=1e-5
        )
    for path, leaf in jax.tree_util.tree_flatten_with_path(st)[0]:
        if jax.tree_util.keystr(path).endswith("[0]['kernel']"):
            assert not np.asarray(leaf)[cut].any()  # moments too
    actor_out, log_alpha = np.asarray(mlp(st.actor, x_new)), float(st.log_alpha)
    resumed.carry, _ = resumed._call(resumed.carry)  # and it trains on (st's arrays are donated)

    # a new run from the old JAX run: its networks, fresh everything else
    comfort = small_jax_run(init_from="old", seed=1)
    warm = GpuTrainer(runs_dir() / "comfort", comfort)
    w = warm.carry["sac"]
    assert warm.transitions == 0 and int(w.actor_opt[1][0].count) == 0
    assert np.asarray(mlp(w.actor, x_new)) == pytest.approx(actor_out, abs=1e-6)
    assert float(w.log_alpha) == pytest.approx(log_alpha)

    # and from a Keras run saved with the old context
    racer = Player(n_obs, ctx - 2, s.sac.replace(replay_size=10, batch_size=1), seed=3)
    racer.save_state(runs_dir() / "keras" / "checkpoint")
    from_keras = GpuTrainer(runs_dir() / "k2", small_jax_run(init_from="keras"))
    k = from_keras.carry["sac"]
    want = racer.actor(x_old).numpy()
    assert np.asarray(mlp(k.actor, x_new)) == pytest.approx(want, abs=1e-5)
    want = racer.critics[1](xa_old).numpy()
    assert np.asarray(mlp(k.critics[1], xa_new)) == pytest.approx(want, abs=1e-5)


def test_obstacles_are_seen_and_hit_as_in_the_numpy_env() -> None:
    o = ObstacleSettings(per_10m=3.0, every_seconds=1e6)
    s = EnvSettings(cars=8, obstacles=o, lidar=LidarSettings(noise=0.0, dropout=0.0))
    track = TrackPool(1, seed=3).tracks[0]
    ref = BatchedEnv(Car.builtin(), track, s, seed=0)
    ref.reset()
    assert len(ref.discs) > 0
    env = GpuEnv(Car.builtin(), [track], s, 8)
    c = as_cars(ref, slots=len(ref.discs) + 2)
    assert np.asarray(env.lidar(c)) == pytest.approx(ref.senses.scan, abs=2e-3)
    # put each car where an obstacle stands: both envs measure the same overlap
    on = np.resize(np.arange(len(ref.discs)), 8)
    ref.state.x[:], ref.state.y[:] = ref.discs[on, 0], ref.discs[on, 1]
    from sdc.simulator.collision import clearance

    want = clearance(track, np.asarray(env.samples, np.float64), ref.state, ref.discs)
    got = np.asarray(env.clearance(as_cars(ref, slots=len(ref.discs))))
    assert (want <= 0).sum() >= 4  # an obstacle wholly under the car touches no outline point
    assert got == pytest.approx(want, abs=2e-3)


def test_every_car_starts_clear_of_its_own_obstacles() -> None:
    o = ObstacleSettings(per_10m=2.0)
    s = EnvSettings(cars=64, obstacles=o)
    env = GpuEnv(Car.builtin(), TrackPool(2, seed=3).tracks, s, 64)
    c, _ = env.reset(jax.random.key(0))
    d = np.asarray(c.discs)
    real = d[..., 2] > 0
    near = np.hypot(d[..., 0] - np.asarray(c.x)[:, None], d[..., 1] - np.asarray(c.y)[:, None])
    assert real.any(axis=1).mean() > 0.9  # nearly every car has some
    assert (near[real] >= o.clear).all()
    assert (
        len({tuple(np.round(row[r][:, :2].ravel(), 3)) for row, r in zip(d, real, strict=True)}) > 8
    )


def test_history_holds_what_the_car_saw_earlier() -> None:
    s = EnvSettings(cars=4, history=4, history_seconds=1.0)
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=3).tracks[0], s, seed=0)
    f, stride = env.frame_size, s.history_stride
    assert env.obs_size == 5 * f and stride == 5  # 20 agent steps a second
    obs = env.reset()
    assert (obs[:, f:] == np.tile(obs[:, :f], 4)).all()  # a fresh car remembers its start
    frames, rng = [obs[:, :f]], np.random.default_rng(0)
    for _ in range(30):
        out = env.step(np.column_stack([rng.uniform(-0.3, 0.3, 4), np.full(4, 0.6), np.zeros(4)]))
        assert not (out.terminated | out.truncated).any()
        frames.append(out.obs[:, :f])
    for k in range(1, 5):
        assert (out.obs[:, k * f : (k + 1) * f] == frames[-1 - k * stride]).all()


def test_some_drives_can_start_on_the_move() -> None:
    s = EnvSettings(cars=1, drift=True, feel_wheelspin=True, lidar=LidarSettings(noise=0.0))
    env = GpuEnv(Car.builtin("drift"), TrackPool(2, seed=3).tracks, s, 512, moving_start=0.5)
    cars, _ = env.reset(jax.random.key(0))
    moving = np.asarray(cars.vx) > 0
    assert 0.4 < moving.mean() < 0.6
    slip = np.degrees(np.asarray(rear_slip_angle(cars, env.params.lr)))
    assert (slip[~moving] == 0).all()
    # nothing about them is chosen: they slide either way, along straights and in corners alike
    assert 0.4 < (slip[moving] > 0).mean() < 0.6
    assert np.abs(np.asarray(cars.steer)[moving]).max() > 0.9 * env.params.max_steer
    cars, out = jax.jit(env.step)(cars, jnp.zeros((512, 3)), jax.random.key(1))
    assert np.isfinite(np.asarray(out.obs)).all()


def test_without_the_entropy_reward_critics_judge_real_points_only() -> None:
    """A driver whose life is worth nothing: the usual SAC target drifts below zero."""
    from sdc.drivers.sac import SACSettings

    s = SACSettings(hidden=(16,), batch_size=32, learning_rate=3e-3, gamma=0.5, tau=0.5)
    acted = jax.random.uniform(jax.random.key(1), (32, 3), minval=-1.0)
    x, nothing = jnp.ones((32, 4)), jnp.zeros(32)
    b = Batch(x, acted, nothing, x, nothing)
    values = {}
    for kind in (True, False):
        agent = SAC(4, s, entropy_reward=kind)
        st = agent.init(jax.random.key(0))
        st = st._replace(log_alpha=jnp.log(0.5))
        update = jax.jit(agent.update)
        for k in range(600):
            st, stats = update(st, b, jax.random.key(k))
        values[kind] = float(stats[1])
    assert abs(values[False]) < 0.1 < abs(values[True])


def test_spread_starts_put_cars_all_along_their_drives() -> None:
    from sdc.gpu.loop import Loop
    from sdc.training.settings import TrainSettings

    with open("experiments/drift.json") as f:
        s = TrainSettings.from_dict(json.load(f))
    assert s.jax is not None
    s = s.replace(jax=s.jax.replace(cars=256, spread_starts=True))
    env = GpuEnv(Car.builtin(s.car), TrackPool(1, seed=0).tracks, s.env, 256)
    ages = np.asarray(Loop(env, s, s.jax).start(jax.random.key(0), None)["cars"].steps)
    assert ages.min() < 0.05 * s.env.max_steps < 0.95 * s.env.max_steps < ages.max()


def test_cars_start_on_the_road_when_the_roads_differ_in_length() -> None:
    """Short roads are padded to the longest one. Cars used to start metres beside them."""
    from sdc.gpu.track import pose_at

    tracks = TrackPool(6, seed=50_000).tracks
    env = GpuEnv(Car.builtin("red"), tracks, EnvSettings(), 256)
    assert len(set(np.asarray(env.tracks.points))) > 1
    cars, _ = env.reset(jax.random.key(0))
    assert float(env.clearance(cars).min()) > 0
    for k, track in enumerate(tracks):
        along = np.linspace(0, track.length, 50, endpoint=False)
        x, y, _, _ = pose_at(env.tracks, jnp.full(50, k), jnp.asarray(along), jnp.ones(50))
        poses = [track.pose_at(float(s)) for s in along]
        assert np.asarray(x) == pytest.approx([p.x for p in poses], abs=1e-2)
        assert np.asarray(y) == pytest.approx([p.y for p in poses], abs=1e-2)
