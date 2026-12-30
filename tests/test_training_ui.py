import time

import numpy as np
import pytest

from sdc.app.live_training import LocalTraining
from sdc.app.scene import Scene
from sdc.simulator.car import Car
from sdc.simulator.env import BatchedEnv
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.settings import EnvSettings
from sdc.training.trainer import Throttle, Trainer
from test_ddqn import tiny_run


def test_throttle_holds_real_time_multiples():
    slept = []
    t = Throttle(0.05)
    t.wait(0, slept.append)
    assert slept == []  # flat out never waits
    t.wait(1, slept.append)
    assert slept[-1] == pytest.approx(0.05, abs=0.01)
    t.wait(4, slept.append)  # a new speed restarts the count
    assert slept[-1] == pytest.approx(0.0125, abs=0.005)
    t.start -= 10  # pretend the loop stalled for 10 s
    n = len(slept)
    t.wait(4, slept.append)
    assert len(slept) == n  # no sleep, and no burst to catch up afterwards either
    t.wait(4, slept.append)
    assert slept[-1] == pytest.approx(0.0125, abs=0.005)


def test_trainer_reports_what_the_ui_needs(tmp_path):
    got: dict[str, list] = {}
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=900))
    trainer.run(report=lambda kind, data: got.setdefault(kind, []).append(data), pace=lambda: 0)
    assert list(got)[:2] == ["start", "track"]
    assert {"frame", "log", "eval", "done"} <= set(got)
    frame = got["frame"][-1]
    assert frame["x"].shape == frame["laps"].shape == (4,)
    assert frame["scan"].shape == (4, len(got["start"][0]["angles"]))
    assert got["log"][-1]["episodes"] == trainer.episodes > 0
    assert got["eval"][-1]["best"] == trainer.best
    assert got["done"][0]["transitions"] == trainer.transitions


def test_scene_beams_start_on_the_car_and_reach_the_scan():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=2).tracks[0], EnvSettings(cars=3), seed=0)
    env.reset()
    scene = Scene.from_env(env, np.zeros(3))
    origin, ends = scene.beams(1)
    assert np.hypot(origin[0] - scene.x[1], origin[1] - scene.y[1]) == pytest.approx(
        abs(env.senses.lidar.mount[0])
    )
    assert np.linalg.norm(ends - origin, axis=1) == pytest.approx(env.exact_scan()[1])
    scene.update(
        {k: np.zeros(5) for k in ("x", "y", "yaw", "vx", "laps")} | {"scan": np.ones((5, 32))}
    )
    assert scene.n == 5
    assert scene.slide is None  # it was for three cars: watching the fifth crashed the window


def test_local_training_runs_in_its_own_process(tmp_path):
    training = LocalTraining(tmp_path / "run", tiny_run(transitions=600), speed=0)
    kinds: list[str] = []
    deadline = time.monotonic() + 240  # a fresh interpreter has to import TensorFlow
    while training.alive and time.monotonic() < deadline:
        kinds += [kind for kind, _ in training.poll()]
        time.sleep(0.1)
    kinds += [kind for kind, _ in training.poll()]
    assert "error" not in kinds
    assert kinds[0] == "start" and kinds[-1] == "done" and "frame" in kinds
    assert (tmp_path / "run" / "checkpoint" / "trainer.json").exists()


def test_local_training_stops_and_saves_when_asked(tmp_path):
    training = LocalTraining(tmp_path / "run", tiny_run(transitions=10**6), speed=1)
    deadline = time.monotonic() + 240
    started = False
    while not started and time.monotonic() < deadline:
        started = any(kind == "frame" for kind, _ in training.poll())
        time.sleep(0.1)
    assert started
    training.stop(wait=60)
    assert not training.alive
    assert (tmp_path / "run" / "checkpoint" / "trainer.json").exists()


def test_a_failed_checkpoint_leaves_the_last_good_one(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    trainer = Trainer(folder, tiny_run(transitions=400))
    trainer.run()
    saved = trainer.transitions

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(trainer.agent, "save_state", out_of_memory)
    trainer.agent.transitions += 1000
    with pytest.raises(MemoryError):
        trainer.checkpoint()
    assert Trainer(folder).transitions == saved

    # killed between the two renames: only checkpoint.old is left
    (folder / "checkpoint").rename(folder / "checkpoint.old")
    assert Trainer(folder).transitions == saved


def test_stop_interrupts_an_evaluation(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=10**6))
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3  # turns true a few steps into the evaluation

    assert trainer._evaluate(stop) is None
    assert not (tmp_path / "run" / "eval.csv").exists()


def test_kill_stops_a_run_at_once(tmp_path):
    training = LocalTraining(tmp_path / "run", tiny_run(transitions=10**6), speed=0)
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline and not any(k == "frame" for k, _ in training.poll()):
        time.sleep(0.1)
    start = time.monotonic()
    training.kill()
    assert not training.alive and time.monotonic() - start < 10


def test_cars_are_drawn_between_steps():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=0), EnvSettings(cars=2), seed=0)
    env.reset()
    before = Scene.from_env(env, np.zeros(2))
    env.step(np.tile([0.0, 1.0, 0.0], (2, 1)))
    after = Scene.from_env(env, np.zeros(2))
    after.x = after.x.copy()
    after.x[1] += 20.0  # car 1 restarted somewhere else
    after.yaw = after.yaw.copy()
    after.yaw[0] = before.yaw[0] + 2 * np.pi - 0.2  # a small turn across the wrap
    half = after.since(before, 0.5)
    assert half.x[0] == pytest.approx((before.x[0] + after.x[0]) / 2)
    assert half.yaw[0] == pytest.approx(before.yaw[0] - 0.1)
    assert half.x[1] == pytest.approx(after.x[1])  # no sweep across the track after a restart
    assert after.since(before, 1.5) is after
    assert after.since(before, -1).x[0] == pytest.approx(before.x[0])


def test_a_sliding_car_leaves_marks_and_a_gripping_one_does_not():
    pytest.importorskip("pyglet")
    from sdc.app.tyre_marks import TyreMarks
    from sdc.simulator.car import Car

    try:
        import pyglet

        pyglet.window.Window(visible=False)
    except Exception:
        pytest.skip("no display")
    marks, p = TyreMarks(), Car.builtin("drift").params()
    for k in range(10):
        marks.follow(0.1 * k, 0.0, 0.0, 0.0, p)
    assert not any(m.opacity for m in marks.marks)
    for k in range(10, 20):
        marks.follow(0.1 * k, 0.0, 0.0, 1.0, p)
    assert sum(m.opacity > 0 for m in marks.marks) == 20  # two wheels, ten steps
    marks.follow(50.0, 0.0, 0.0, 1.0, p)  # it started again elsewhere: no line across the map
    assert sum(m.opacity > 0 for m in marks.marks) == 20


def test_practice_moves_on_once_the_driver_can_lap_the_track(tmp_path):
    settings = tiny_run(transitions=10**6).replace(new_track="lap", train_tracks=3)
    trainer = Trainer(tmp_path / "run", settings)
    seen = []

    def report(kind, data):
        if kind == "track":
            seen.append(data["spec"].id)
        if kind == "log" and len(seen) < 2:
            trainer.progress.last_laps.extend([1.5] * 20)  # as if it drove well

    trainer.run(stop=lambda: len(seen) >= 2 or trainer.transitions > 3000, report=report)
    assert len(seen) == 2 and seen[0] != seen[1]


def test_the_beams_on_screen_hold_still_while_the_car_does():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=2).tracks[0], EnvSettings(cars=2), seed=0)
    env.reset()
    before = Scene.from_env(env, np.zeros(2)).scan
    sensed = env.senses.scan.copy()
    for _ in range(4):
        env.step(np.zeros((2, 3)))
    assert Scene.from_env(env, np.zeros(2)).scan == pytest.approx(before)
    assert np.abs(env.senses.scan - sensed).max() > 0.01  # the driver's reading is never exact
