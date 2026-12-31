"""Local training in a separate process, so the window never blocks.

The trainer runs in a spawned process and reports through a queue: logs, evaluations, the
track it's on and sampled car positions. The window drains the queue every frame and only
draws. Speed, pause and stop go the other way through shared values, changes to the car and the
tracks through a second queue.

The child is spawned, so it re-imports the parent's main script: a script that starts training
has to keep its window imports under `if __name__ == "__main__"` (`sdc view` does).
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sdc.quiet import hide_tensorflow_notes
from sdc.training.library import tests_of

if TYPE_CHECKING:
    from sdc.simulator.car_condition import Tuning
    from sdc.simulator.rewards import RewardWeights
    from sdc.training.settings import TrainSettings
    from sdc.training.trainer import Change

STOP_WAIT = 60.0  # seconds a stopping run gets to save before it's killed

MOVED_SHOWN = 4.0  # seconds that the card says there is a new track
FOREVER = 10**12  # steps: train until someone stops it

Message = tuple[str, dict[str, Any]]


def _work(
    folder: str,
    settings: dict[str, Any] | None,
    overrides: dict[str, Any],
    messages: Any,
    speed: Any,
    wishes: Any,
    paused: Any,
    stopping: Any,
    hurrying: Any,
) -> None:
    def report(kind: str, data: dict[str, Any]) -> None:
        # frames are only a view and can be dropped; everything else must arrive
        with contextlib.suppress(queue.Full):
            messages.put((kind, data), block=kind != "frame", timeout=5)

    def pace() -> float:
        while paused.is_set() and not stopping.is_set():
            time.sleep(0.05)
        return float(speed.value)

    def changes() -> list[Change]:
        return waiting(wishes)

    hide_tensorflow_notes()
    try:
        from sdc.training.settings import TrainSettings
        from sdc.training.trainer import Trainer

        if (Path(folder) / "settings.json").exists():  # go on with that one
            trainer = Trainer(Path(folder))
            trainer.keep_settings(**overrides)
        else:
            base = TrainSettings.from_dict(settings) if settings else TrainSettings()
            env = overrides.pop("env", None)  # changes to the env settings, e.g. the rewards
            if env:
                base = base.replace(env=base.env.replace(**env))
            trainer = Trainer(Path(folder), base.replace(**overrides) if overrides else base)
        trainer.run(stopping.is_set, report, pace, changes, hurrying.is_set)
    except Exception as e:
        report("error", {"message": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})


def say(text: str) -> None:
    """A line in the terminal, with the time."""
    print(time.strftime("%H:%M:%S"), "", text, flush=True)


def waiting(messages: Any, limit: int = 500) -> list[Any]:
    """What is in a queue, oldest first, without blocking."""
    out: list[Any] = []
    for _ in range(limit):
        try:
            out.append(messages.get_nowait())
        except queue.Empty:
            break
    return out


class LocalTraining:
    def __init__(
        self,
        folder: Path,
        settings: TrainSettings | None = None,
        speed: float = 1.0,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """`overrides` change fields of the settings in the child, so the window never has to
        import the trainer (and TensorFlow) just to build them. If `folder` already holds a run,
        that run goes on, with its own settings and the `overrides`."""
        self.folder = folder
        ctx = mp.get_context("spawn")  # a clean interpreter: no window, no GL in the child
        self.messages: Any = ctx.Queue(maxsize=512)
        self.speed: Any = ctx.Value("d", speed)
        self.wishes: Any = ctx.Queue()
        self.wishes.cancel_join_thread()  # a child that has quit reads no more of them
        self.paused: Any = ctx.Event()
        self.stopping: Any = ctx.Event()
        self.hurrying: Any = ctx.Event()  # skip the exam, just save
        args = (
            str(folder),
            settings.to_dict() if settings else None,
            overrides or {},
            self.messages,
            self.speed,
            self.wishes,
            self.paused,
            self.stopping,
            self.hurrying,
        )
        self.started = time.monotonic()
        self.stop_asked = 0.0  # when Stop was pressed
        self.saving_since = 0.0
        self.moved_at = -MOVED_SHOWN  # when practice last went to another track
        self.phase = "getting ready"
        self.wants = ""  # the name of its goal
        self.numbers: dict[str, Any] = {}  # the latest, by the names the trainer uses
        self.tests = [row["laps"] for row in tests_of(folder)]  # laps in each test so far
        self.ended = ""  # how it ended, once it has
        self.process = ctx.Process(target=_work, args=args, daemon=True)
        self.process.start()

    @property
    def alive(self) -> bool:
        return self.process.is_alive()

    def poll(self, limit: int = 500) -> list[Message]:
        """Messages waiting in the queue, oldest first, without blocking."""
        return waiting(self.messages, limit)

    def read(self) -> list[Message]:
        """What happened since the last time. Call this every frame."""
        news = self.poll()
        for kind, data in news:
            if kind == "start":
                self.phase, self.numbers["goal"] = "learning", data["goal"]
                say(f"training {self.folder.name}")
            elif kind == "goal":
                self.numbers["goal"] = data["goal"]
            elif kind == "frame":
                if not self.saving_since:
                    self.phase = self._doing(data["testing"])
                for name in ("transitions", "episodes", "epsilon", "cleared"):
                    self.numbers[name] = data[name]
            elif kind == "moved":
                self.moved_at = time.monotonic()
            elif kind == "saving":
                self.phase, self.saving_since = "saving", self.saving_since or time.monotonic()
            elif kind == "log":
                self.numbers["laps"] = data["laps"]
            elif kind == "eval":
                self.numbers["best"] = data["best_laps"]
                self.numbers["speed"] = max(data["mean_speed"], 0) * 3.6
                self.numbers["g"] = data["mean_g"]
                self.tests.append(data["laps"])
                say(
                    f"{data['transitions']:>11,} steps   test: {max(data['laps'], 0):4.1f} laps, "
                    f"{data['crash_rate']:4.0%} crashed, {self.numbers['speed']:3.0f} km/h, "
                    f"{data['mean_g']:.2f} g   best: {max(data['best_laps'], 0):.1f} laps"
                )
            elif kind == "done":
                self.ended = f"saved at {data['transitions']:,} steps"
                say(f"{self.folder.name}: {self.ended}")
            elif kind == "error":
                self.ended = f"{self.folder.name} failed: {data['message'][:60]}"
                print(data["trace"])
        saving = time.monotonic() - self.saving_since if self.saving_since else 0.0
        if self.alive and saving > STOP_WAIT:
            self.kill()
            self.ended = f"{self.folder.name}: saving took too long, stopped without it"
        if not self.alive and not self.ended:  # died without a word
            self.ended = f"{self.folder.name}: training quit (exit {self.process.exitcode})"
        return news

    def _doing(self, testing: bool) -> str:
        if testing:
            return "last test" if self.stop_asked else "test drive"
        moved = time.monotonic() - self.moved_at < MOVED_SHOWN
        return "new track" if moved else "learning"

    def lines(self) -> list[tuple[str, str]]:
        """The training card: a name and a value per line."""

        def show(name: str, form: str) -> str:
            value = self.numbers.get(name)
            if value in (None, ""):
                return "-"
            return form.format(max(value, 0))  # a car that rolled back a bit: 0 laps, not -0.0

        goal, steps = self.numbers.get("goal"), show("transitions", "{:,}")
        if goal and goal < FOREVER and steps != "-":
            steps += f"  ({self.numbers['transitions'] / goal:.0%})"
        return [
            ("Goal", self.wants),
            ("Steps", steps),
            ("Episodes", show("episodes", "{:,}")),
            ("Laps per episode", show("laps", "{:.1f}")),
            ("Last test", f"{max(self.tests[-1], 0):.1f} laps" if self.tests else "-"),
            ("Speed in it", show("speed", "{:.0f} km/h")),
            ("G-force in it", show("g", "{:.2f} g")),
            ("Best test", show("best", "{:.1f} laps")),
            ("Exploration", show("epsilon", "{:.0%}")),
            ("Every test so far", ""),  # over the bars
        ]

    def set_speed(self, speed: float) -> None:
        self.speed.value = speed

    def change_car(self, tuning: Tuning, slides: bool) -> None:
        self.wishes.put(("car", (tuning, slides)))

    def practise_on(self, tracks: dict[str, Any]) -> None:
        """`tracks`: the TrainSettings fields that say which."""
        self.wishes.put(("tracks", tracks))

    def next_track(self) -> None:
        self.wishes.put(("next track", None))

    def test_now(self) -> None:
        """Take the exam now; practice goes on after it where it was."""
        self.wishes.put(("exam", None))

    def test_every(self, steps: int) -> None:
        self.wishes.put(("exam every", steps))

    def reward(self, goal: RewardWeights, name: str) -> None:
        """Another goal from now on, called `name` in the app."""
        if self.wants and name != self.wants:
            say(f"the goal is now: {name}")
        self.wants = name
        self.numbers["best"] = None  # that was for the old goal
        self.wishes.put(("rewards", goal))

    def train_for(self, steps: int) -> None:
        """It stops, and saves, after this many steps from its start."""
        self.wishes.put(("steps", steps))

    def pause(self, on: bool) -> None:
        if on:
            self.paused.set()
        else:
            self.paused.clear()

    def kill(self) -> None:
        """Stop it now, without saving. Checkpoints are swapped in whole, so the last one
        on disk stays good and the run resumes from there."""
        self.stopping.set()
        if self.alive:
            self.process.terminate()
            self.process.join(5)

    def finish(self) -> None:
        """Stop learning, take a last exam and save."""
        self.stop_asked = time.monotonic()
        self.stopping.set()
        self.paused.clear()

    def stop(self, wait: float = 0.0) -> None:
        """Save and stop, without an exam. Saving takes a while: give it `wait` seconds."""
        self.stop_asked = self.stop_asked or time.monotonic()
        self.phase, self.saving_since = "saving", self.saving_since or time.monotonic()
        self.hurrying.set()
        self.stopping.set()
        self.paused.clear()
        deadline = time.monotonic() + wait
        while self.alive and time.monotonic() < deadline:
            self.poll()  # a full queue would leave the child blocked on put
            self.process.join(0.1)
