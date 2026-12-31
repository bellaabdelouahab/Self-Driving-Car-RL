import time
from dataclasses import replace

import numpy as np
import pytest

from sdc.app.live_training import LocalTraining
from sdc.app.scene import Scene, Timeline
from sdc.settings import SettingsError
from sdc.simulator.car import Car
from sdc.simulator.car_condition import Tuning
from sdc.simulator.env import BatchedEnv
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.rewards import RewardWeights
from sdc.simulator.settings import EnvSettings
from sdc.training.library import rename_run, saved_trainings
from sdc.training.trainer import Progress, Throttle, Trainer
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
    assert got["eval"][-1]["best_laps"] == trainer.best_laps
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


def test_cars_move_steadily_when_the_steps_come_late():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=2).tracks[0], EnvSettings(cars=1), seed=0)
    env.reset()
    first = Scene.from_env(env, np.zeros(1))
    line, shown = Timeline(first, 0.05), []
    late = [0.0, 0.015, 0.002, 0.012, 0.0, 0.018, 0.004, 0.01]
    steps = [(100 + 0.05 * k, replace(first, x=first.x + 0.2 * k)) for k in range(40)]
    for now in np.arange(100.5, 101.8, 1 / 60):
        while steps and steps[0][0] + late[len(steps) % 8] <= now:
            due, scene = steps.pop(0)
            line.add(scene, due, now)
        shown.append(line.at(now).x[0])
    pace = np.diff(shown) * 60  # 0.2 m per step is 4 m/s
    assert pace[5:].min() > 3.5 and pace[5:].max() < 4.5


def test_the_track_and_the_car_can_change_while_it_trains(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=10**6))
    mine = TrackPool(1, seed=77).tracks[0].spec
    mine.save(tmp_path / "mine.track.json")
    slippery = Tuning(grip=0.6, power=0.8)
    todo = [
        [("car", (slippery, True)), ("steps", 1500)],
        [("tracks", {"train_tracks": 0, "track_files": (str(tmp_path / "mine.track.json"),)})],
    ]
    seen = []

    def report(kind, data):
        if kind == "track":
            seen.append(data["spec"].id)

    trainer.run(
        report=report,
        changes=lambda: todo.pop(0) if todo else [],
    )
    practised = [name for name in seen if not name.startswith("gen-10000")]  # that's the exam's
    assert len(practised) >= 2 and set(practised[1:]) == {mine.id}  # there at once, and it stays
    assert trainer.env.condition.tuning == slippery and trainer.env.car_drift.all()
    again = Trainer(tmp_path / "run")  # and a resumed run goes on like that
    assert again.settings.env.drift and [t.spec.id for t in again.pool.tracks] == [mine.id]


def test_a_resumed_training_is_the_one_that_was_stopped(tmp_path):
    folder = tmp_path / "run"
    trainer = Trainer(folder, tiny_run(transitions=1600))
    worn = Tuning(grip=0.7, power=0.9)
    trainer.run(changes=lambda: [("car", (worn, False))])
    (saved,) = saved_trainings(tmp_path)
    assert saved.steps == trainer.transitions and saved.tuning["grip"] == 0.7
    (folder / "eval.csv").open("a").write("999999" + ",0" * 8 + "\n")  # driven after the save
    again = Trainer(folder)
    assert again.env.condition.tuning == worn and again.best == trainer.best
    assert "999999" not in (folder / "eval.csv").read_text()
    obs, context = again.env.reset(), again.env.context
    actions: list[np.ndarray] = []
    for agent in (trainer.agent, again.agent):
        actions.append(agent.choose_action(obs, context, deterministic=True))
    assert np.array_equal(*actions)
    old, new = trainer.agent.replay, again.agent.replay
    assert new.size == old.size and np.array_equal(new.obs[: new.size], old.obs[: old.size])
    again.keep_settings(transitions=2400)
    again.run()
    assert again.transitions >= 2400 and again.agent.updates > trainer.agent.updates


def test_a_renamed_training_still_goes_on(tmp_path):
    folder = tmp_path / "trained-1"
    folder.mkdir()
    track = folder / "practice.track.json"
    TrackPool(1, seed=77).tracks[0].spec.save(track)
    Trainer(folder, tiny_run().replace(train_tracks=0, track_files=(str(track),))).checkpoint()
    (tmp_path / "taken").mkdir()
    with pytest.raises(SettingsError):
        rename_run(folder, "taken")
    new = rename_run(folder, " My/racer ")
    assert new.name == "My racer" and not folder.exists()
    assert len(Trainer(new).pool.tracks) == 1


def test_an_exam_can_be_watched(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=900))
    frames = []
    trainer.run(report=lambda kind, data: frames.append(data) if kind == "frame" else None)
    testing = [f["testing"] for f in frames]
    assert any(testing) and not testing[0]
    assert all(len(f["x"]) == 2 for f in frames if f["testing"])  # the exam's own cars


def test_it_takes_a_last_exam_unless_told_to_hurry(tmp_path):
    for hurry, exams in ((False, 1), (True, 0)):
        trainer = Trainer(tmp_path / f"run {hurry}", tiny_run(transitions=10**6))
        kinds: list[str] = []
        trainer.run(
            stop=lambda t=trainer: t.transitions >= 300,
            report=lambda kind, data, k=kinds: k.append(kind),
            hurry=lambda h=hurry: h,
        )
        assert kinds.count("eval") == exams and kinds[-2:] == ["saving", "done"]


def test_an_exam_and_another_track_when_asked(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=300).replace(train_tracks=3))
    todo: list[list] = [[("exam", None)], [("next track", None)]]
    kinds: list[str] = []
    before = []

    def changes():
        before.append(trainer.env.track)
        return todo.pop(0) if todo else []

    trainer.run(report=lambda kind, data: kinds.append(kind), changes=changes)
    assert kinds.count("eval") == 1 and kinds.index("eval") < kinds.index("moved")
    assert before[1] is before[0]  # practice goes on where it was after the exam
    assert before[2] is not before[1]


def test_the_best_driver_is_the_best_with_the_car_as_it_is_now(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=10**6))
    trainer._evaluate()
    trainer.best = 1000.0  # a great score, with the car as built
    trainer._evaluate()
    assert trainer.best == 1000
    trainer._change_car(Tuning(power=0.5), False)
    trainer._evaluate()
    assert trainer.best < 1000


def test_the_beams_on_screen_hold_still_while_the_car_does():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=2).tracks[0], EnvSettings(cars=2), seed=0)
    env.reset()
    before = Scene.from_env(env, np.zeros(2)).scan
    sensed = env.senses.scan.copy()
    for _ in range(4):
        env.step(np.zeros((2, 3)))
    assert Scene.from_env(env, np.zeros(2)).scan == pytest.approx(before)
    assert np.abs(env.senses.scan - sensed).max() > 0.01  # the driver's reading is never exact


def test_the_goal_and_the_exams_can_change_while_it_trains(tmp_path):
    smooth = RewardWeights(speed=0.2, jerk=1.0, g_force=4.0)
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=1200))
    todo = {400: ("rewards", smooth), 600: ("exam every", 200)}
    exams, learned = [], []

    def changes():
        due = [at for at in todo if trainer.transitions >= at]
        return [todo.pop(at) for at in due]

    def report(kind, data):
        if kind == "eval":
            exams.append(data["transitions"])
            learned.append(trainer.weights(1)[0])

    trainer.best, trainer.best_laps = 1000.0, 50.0  # a great score, but for the first goal
    trainer.run(report=report, changes=changes)
    assert exams == [800, 1000, 1200]
    assert np.array_equal(learned[0], smooth.vector())
    assert np.array_equal(trainer.env.car_weights[0], smooth.vector())
    assert trainer.best < 1000 and trainer.best_laps < 50
    again = Trainer(tmp_path / "run")  # and a resumed run goes on like that
    assert again.settings.env.rewards == smooth and again.settings.eval_every == 200
    assert np.array_equal(again.weights(1)[0], smooth.vector())
    assert (again.best, again.best_laps, again.best_at) == (
        trainer.best,
        trainer.best_laps,
        trainer.best_at,
    )
    (saved,) = saved_trainings(tmp_path)
    assert saved.best == trainer.best_laps


def test_a_driver_saved_right_after_a_new_goal_is_the_one_that_learns_it(tmp_path):
    trainer = Trainer(tmp_path / "run", tiny_run(transitions=10**6))
    trainer._evaluate()
    file = tmp_path / "run" / "best.keras"
    file.write_bytes(b"the driver of the old goal")
    trainer.run(
        stop=lambda: trainer.transitions >= 300,
        changes=lambda: [("rewards", RewardWeights(speed=0.9))],
    )
    assert file.stat().st_size > 1000 and saved_trainings(tmp_path)[0].best is None


def test_a_track_is_cleared_by_the_tries_that_get_all_the_way_round():
    env = BatchedEnv(Car.builtin(), TrackPool(1, seed=2).tracks[0], EnvSettings(cars=4), seed=0)
    env.reset()
    step, progress = env.step(np.zeros((4, 3))), Progress(4)

    def drive(laps, crashed):
        ended = np.array(crashed, dtype=bool)
        metres = np.array(laps) * 50.0
        progress.add(
            replace(step, episode_progress=metres, terminated=ended, truncated=ended & False), 50.0
        )

    drive([0.2, 0.3, 0.5, 0.5], [1, 1, 0, 0])
    assert progress.cleared() is None  # too early to say
    drive([0.1, 0.1, 1.1, 0.9], [1, 1, 0, 0])
    assert progress.cleared() == pytest.approx(1 / 5)  # at once, not when that drive ends
    drive([0.1, 0.1, 2.3, 0.9], [0, 0, 1, 1])  # a crash after its laps is no failed try
    assert progress.cleared() == pytest.approx(1 / 6)
    progress.restart(new_track=False)
    assert progress.cleared() is not None
    progress.restart(new_track=True)
    assert progress.cleared() is None


def test_practice_can_stay_on_a_track_until_told_to_move(tmp_path):
    settings = tiny_run(transitions=1800).replace(new_track="stay", train_tracks=4)
    kinds: list[str] = []
    Trainer(tmp_path / "run", settings).run(report=lambda kind, data: kinds.append(kind))
    assert kinds.count("eval") >= 2 and "moved" not in kinds
