"""Loads a trained driver in the background: TensorFlow takes seconds to start, and the window
shouldn't freeze meanwhile."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sdc.simulator.car import Car
from sdc.simulator.env import BatchedEnv
from sdc.simulator.track import Track
from sdc.training.library import RunInfo

if TYPE_CHECKING:
    from sdc.drivers.base import Agent


@dataclass
class Loaded:
    name: str
    agent: Agent
    env: BatchedEnv  # with the car and physics it learned with


class DriverLoader:
    def __init__(self) -> None:
        self.name = ""  # the driver being loaded
        self._result: Loaded | str | None = None

    def start(self, run: RunInfo, track: Track, cars: int) -> None:
        self.name = run.name
        args = (run, track, cars)
        threading.Thread(target=self._load, args=args, daemon=True).start()

    def take(self) -> Loaded | str | None:
        """The driver once it's there, or what went wrong. None while it's loading."""
        result, self._result = self._result, None
        if result is not None:
            self.name = ""
        return result

    def _load(self, run: RunInfo, track: Track, cars: int) -> None:
        try:
            from sdc.drivers.load import load_player
            from sdc.training.settings import TrainSettings

            settings = TrainSettings.load(run.folder / "settings.json")
            env = BatchedEnv(Car.builtin(settings.car), track, settings.env.replace(cars=cars))
            path = run.folder / "best.keras"
            agent = load_player(path, env.obs_size, env.context_size, settings.sac)
            self._result = Loaded(run.name, agent, env)
        except Exception as e:  # a broken run folder shouldn't take the window down
            self._result = f"can't load {run.name}: {e}"[:70]
