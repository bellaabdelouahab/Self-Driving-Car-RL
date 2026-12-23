import hashlib
import json
from pathlib import Path

import pytest

from sdc.drivers.sac import SACSettings
from sdc.settings import SettingsError
from sdc.simulator.settings import EnvSettings
from sdc.training import kaggle_worker as worker
from sdc.training.library import import_run
from sdc.training.settings import TrainSettings


def test_the_worker_leaves_a_run_the_app_imports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = TrainSettings(
        algorithm="sac",
        transitions=400,
        train_tracks=1,
        eval_tracks=1,
        eval_cars=1,
        eval_every=400,
        checkpoint_every=400,
        keep_episodes=False,
        env=EnvSettings(cars=2, episode_seconds=2.0),
        sac=SACSettings(learning_starts=100, batch_size=16, replay_size=1000, hidden=(8,)),
    )
    settings.save(tmp_path / "tiny.json")
    own = hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()
    # two runs side by side, as on Kaggle's two GPUs, each with its own log
    runs = ["--settings", "tiny.json", "--run", "tiny", "--settings", "tiny.json", "--run", "twin"]
    worker.main(["--commit", "x", "--sha256", own, "--no-install", *runs])
    for name in ("tiny", "twin"):
        archive = tmp_path / "sdc-cloud" / f"{name}.zip"
        assert archive.exists() and (tmp_path / "sdc-cloud" / f"{name}.log").stat().st_size
        info = import_run(archive, tmp_path / "library")
        assert info.name == name and [int(r["transitions"]) for r in info.evals] == [400]


def test_a_changed_worker_refuses_to_run():
    with pytest.raises(SystemExit, match="refusing"):
        worker.check_self("0" * 64)


def test_kaggle_push_refuses_a_busy_kernel_and_pins_the_worker(tmp_path, monkeypatch):
    from sdc.settings import SettingsError
    from sdc.training import kaggle

    calls: list[tuple[str, ...]] = []
    state = {"status": 'has status "KernelWorkerStatus.RUNNING"'}

    def fake(*args: str) -> str:
        calls.append(args)
        return state["status"] if args[1] == "status" else ""

    monkeypatch.setattr(kaggle, "kaggle", fake)
    args = ["--commit", "abc", "--settings", "s.json", "--run", "r", "--no-deps"]
    with pytest.raises(SettingsError, match="running already"):
        kaggle.push(tmp_path, "me/sdc-r", "https://x/worker.py", "f" * 64, args)
    assert not any(c[1] == "push" for c in calls)

    state["status"] = 'has status "KernelWorkerStatus.COMPLETE"'
    kaggle.push(tmp_path, "me/sdc-r", "https://x/worker.py", "f" * 64, args)
    assert calls[-1][:2] == ("kernels", "push") and "--accelerator" in calls[-1]
    script = (tmp_path / "run.py").read_text()
    compile(script, "run.py", "exec")
    assert "f" * 64 in script and "'--no-deps'" in script
    assert kaggle.slug("JAX race_decay seed0") == "sdc-jax-race-decay-seed0"


def test_kaggle_status_of_a_new_kernel_is_none(monkeypatch):
    from sdc.settings import SettingsError
    from sdc.training import kaggle

    def denied(*args: str) -> str:
        raise SettingsError("kaggle kernels status: Permission 'kernels.get' was denied")

    monkeypatch.setattr(kaggle, "kaggle", denied)
    assert kaggle.status("me/sdc-new") == "none"


@pytest.mark.parametrize("ran_before", [False, True])
def test_a_run_stuck_in_the_queue_starts_over(tmp_path, monkeypatch, ran_before):
    from sdc.training import kaggle

    states = {"me/sdc-r": ["complete", "complete", "queued", "complete"]} if ran_before else {}
    pushed, deleted = [], []

    def fake(*args: str) -> str:
        if args[1] == "push":
            name = json.loads((tmp_path / "kernel-metadata.json").read_text())["id"]
            pushed.append(name)
            states.setdefault(name, ["queued"] if len(pushed) == 1 else ["running", "complete"])
        elif args[1] == "delete":
            deleted.append(args[2])
        elif args[2] not in states:
            raise SettingsError("404 not found")
        else:
            left = states[args[2]]
            now = left.pop(0) if len(left) > 1 else left[0]
            return f'has status "KernelWorkerStatus.{now.upper()}"'
        return ""

    monkeypatch.setattr(kaggle, "kaggle", fake)
    monkeypatch.setattr(kaggle, "PATIENCE", -1.0)
    monkeypatch.setattr(kaggle.time, "sleep", lambda _: None)
    kernel, state = kaggle.push_and_follow(tmp_path, "me/sdc-r", "https://x/w.py", "f" * 64, [])
    assert state == "complete"
    if ran_before:  # its earlier results are still there, so it is left to wait
        assert pushed == ["me/sdc-r"] and not deleted
    else:
        assert deleted == ["me/sdc-r"] and pushed == ["me/sdc-r", kernel] and kernel != "me/sdc-r"
