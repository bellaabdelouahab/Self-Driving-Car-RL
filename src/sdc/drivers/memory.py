"""A memory for the driver: it feels how the car responds and says what it thinks has changed.

An LSTM (a small network that remembers) reads only what the car itself feels: its speed,
sideways speed, turning, steering, throttle and handbrake. From those it guesses five things
about the car, `GUESSES`: how much grip the tyres have, whether the steering pulls, and so on.
The driver gets the five guesses next to its usual observation. It is never told the truth.

While training, the simulator knows the right answers, so the memory simply learns to guess
them. That happens on the GPU (gpu/memory.py); this file runs the same network in NumPy,
to drive with it in the app.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from sdc.settings import Settings, SettingsError

# Each is 0 for a car as built: grip - 1, the steering pull, the share of braking lost, and how
# much more or less the steering and the throttle do than they should.
GUESSES = ("grip", "pull", "brake_lost", "steer_gain", "throttle_gain")
FEEL_SCALE = 4.0  # brings the small motion readings up to about -1..1 for the network


def _first_design(values: dict[str, Any]) -> dict[str, Any]:
    """Schema 1 trained the memory through the driver's rewards and had more settings."""
    kept = ("units", "sequence", "burn_in", "stretches")
    return {k: v for k, v in values.items() if k in kept}


@dataclass(frozen=True)
class MemorySettings(Settings):
    SCHEMA: ClassVar[int] = 2
    MIGRATIONS: ClassVar = {1: _first_design}

    units: int = 64  # the LSTM's size
    # it learns from stretches of this many steps; the first `burn_in` are not scored, since
    # nobody can tell the grip before having driven a little
    sequence: int = 80
    burn_in: int = 20
    stretches: int = 64  # per update, each from a random car and time
    updates: int = 16  # per training call
    learning_rate: float = 1e-3

    def validate(self) -> None:
        if min(self.units, self.stretches, self.updates) < 1 or self.learning_rate <= 0:
            raise SettingsError("memory: units, stretches, updates and rate must be positive")
        if not 0 <= self.burn_in < self.sequence:
            raise SettingsError("memory: burn_in must be in [0, sequence)")


def feel_columns(beams: int, motion_inputs: int) -> slice:
    """The part of the observation the car feels: motion, steering, throttle and handbrake."""
    return slice(beams, beams + motion_inputs + 3)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def lstm_step(
    p: dict[str, np.ndarray], h: np.ndarray, c: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One step of the LSTM: `c` is what it remembers, `h` what it says about it."""
    keep_new, keep_old, new, show = np.split(x @ p["wx"] + h @ p["wh"] + p["b"], 4, axis=-1)
    c = sigmoid(keep_old) * c + sigmoid(keep_new) * np.tanh(new)
    return sigmoid(show) * np.tanh(c), c


def memory_path(policy: Path) -> Path:
    """Where the memory of the policy at `policy` (best.keras) is kept: best.memory.npz."""
    return policy.with_name(policy.name.split(".")[0] + ".memory.npz")


class Remembering:
    """A driver with its memory. Call `forget` for the cars that start over."""

    def __init__(self, driver: Any, params: dict[str, np.ndarray]) -> None:
        self.driver = driver
        self.p = {k: np.asarray(v, np.float64) for k, v in params.items()}
        # files from the first design read everything and hand over 16 numbers of their own
        self.first_design = "belief_w" in self.p
        self.units = self.p["wh"].shape[0]
        self.h = self.c = np.zeros((0, self.units))
        self.guesses: np.ndarray | None = None  # (cars, len(GUESSES)), for the app to show

    @classmethod
    def load(cls, driver: Any, path: Path) -> Remembering:
        with np.load(path) as data:
            kind = SelfTaught if "mean" in data else cls
            return kind(driver, dict(data))

    def forget(self, mask: np.ndarray | None = None) -> None:
        every = slice(None) if mask is None else mask
        self.h[every] = 0.0
        self.c[every] = 0.0

    def feel(self, obs: np.ndarray, context: np.ndarray) -> np.ndarray:
        """Take in one step of every car; what the driver is told about it."""
        if len(self.h) != len(obs):
            self.h = np.zeros((len(obs), self.units))
            self.c = np.zeros((len(obs), self.units))
        if self.first_design:
            x = np.hstack([obs, context])[:, : self.p["wx"].shape[0]]  # without newer rewards
        else:
            start, stop = self.p["feels"].astype(int)
            x = obs[:, start:stop] * FEEL_SCALE
        self.h, self.c = lstm_step(self.p, self.h, self.c, x)
        self.guesses = self.h @ self.p["guess_w"] + self.p["guess_b"]
        if self.first_design:
            return np.tanh(self.h @ self.p["belief_w"] + self.p["belief_b"])
        return self.guesses

    def choose_action(
        self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False
    ) -> Any:
        told = self.feel(obs, context).astype(np.float32)
        return self.driver.choose_action(
            np.hstack([obs, told]), context, deterministic=deterministic
        )

    def to_controls(self, action: Any) -> np.ndarray:
        return self.driver.to_controls(action)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.driver, name)


class SelfTaught(Remembering):
    """A driver from the general learner (general/learner.py). It measures its senses itself, also
    reads its last action, and is handed everything its memory holds."""

    def __init__(self, driver: Any, params: dict[str, np.ndarray]) -> None:
        super().__init__(driver, params)
        self.last = np.zeros((0, len(self.p["mean"])))  # what it did last, after empty senses

    def forget(self, mask: np.ndarray | None = None) -> None:
        super().forget(mask)
        self.last[slice(None) if mask is None else mask] = 0.0

    def choose_action(
        self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False
    ) -> Any:
        if len(self.h) != len(obs):
            self.h = self.c = np.zeros((len(obs), self.units))
            self.last = np.zeros((len(obs), len(self.p["mean"])))
        x = self.last.copy()
        x[:, : obs.shape[1]] = obs
        x = np.clip((x - self.p["mean"]) / self.p["spread"], -10, 10)
        self.h, self.c = lstm_step(self.p, self.h, self.c, x)
        action = self.driver.choose_action(
            np.hstack([x, self.h]).astype(np.float32), context, deterministic=deterministic
        )
        self.last[:, obs.shape[1] :] = action
        return action


def extra_inputs(path: Path, obs_size: int) -> int:
    """How many numbers the memory at `path` hands the driver besides the observation."""
    with np.load(path) as data:
        if "mean" in data:
            return len(data["mean"]) - obs_size + data["wh"].shape[0]
        return len(data["belief_b"] if "belief_b" in data else data["guess_b"])
