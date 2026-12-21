"""A memory beside the driver: an LSTM reads every observation and hands the driver a short
belief, so it can feel how the car responds (a slippery road, a fault) without being told.

The driver stays the usual network; its inputs are the observation, then the belief, then the
context. While training, a guess head on the memory predicts what the simulator knows (the
grip and the faults), which teaches the memory faster than the rewards alone; it is not used
to drive. The memory trains on the GPU (jax/agents/memory.py); this is the same network in
NumPy, to drive with in the app.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from sdc.settings import Settings, SettingsError

# what the guess head predicts, each 0 for a car as built: grip - 1, the steering pull, brake
# force lost, steering and throttle gains - 1 (the last four 0 until their fault sets in)
TRUTHS = ("grip", "pull", "brake_lost", "steer_gain", "throttle_gain")


@dataclass(frozen=True)
class MemorySettings(Settings):
    SCHEMA: ClassVar[int] = 1

    units: int = 128  # the LSTM's size
    belief: int = 16  # numbers it hands the driver each step
    # training stretches, in agent steps: the first `burn_in` only rebuild the memory, the
    # rest are learnt from. It learns to look back about as far as a stretch is long
    sequence: int = 80
    burn_in: int = 40
    # stretches per update, each from a random car and time. Steps within one are much alike,
    # so too few make a noisy update (a batch of 256 single steps was only 6 stretches)
    stretches: int = 64
    guess_weight: float = 1.0  # of the guess loss, next to the critics'

    def validate(self) -> None:
        if min(self.units, self.belief, self.stretches) < 1:
            raise SettingsError("memory: units, belief and stretches must be positive")
        if not 0 <= self.burn_in < self.sequence:
            raise SettingsError("memory: burn_in must be in [0, sequence)")
        if self.guess_weight < 0:
            raise SettingsError("memory: guess_weight can't be negative")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def lstm_step(
    p: dict[str, np.ndarray], h: np.ndarray, c: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One step of the cell: gates in the order input, forget, cell, output."""
    z = x @ p["wx"] + h @ p["wh"] + p["b"]
    i, f, g, o = np.split(z, 4, axis=-1)
    c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
    return sigmoid(o) * np.tanh(c), c


def belief_of(p: dict[str, np.ndarray], h: np.ndarray) -> np.ndarray:
    return np.tanh(h @ p["belief_w"] + p["belief_b"])


def memory_path(policy: Path) -> Path:
    """Where the memory of the policy at `policy` (best.keras) is kept: best.memory.npz."""
    return policy.with_name(policy.name.split(".")[0] + ".memory.npz")


class Remembering:
    """A driver with its memory: `act` feeds the memory each car's observation and the driver
    the belief. `forget` starts the memory of cars that start over afresh."""

    def __init__(self, driver: Any, params: dict[str, np.ndarray], cars: int = 0) -> None:
        self.driver = driver
        self.p = {k: np.asarray(v, np.float64) for k, v in params.items()}
        self.units = self.p["wh"].shape[0]
        self.h = np.zeros((cars, self.units))
        self.c = np.zeros((cars, self.units))

    @classmethod
    def load(cls, driver: Any, path: Path) -> Remembering:
        with np.load(path) as data:
            return cls(driver, dict(data))

    def forget(self, mask: np.ndarray | None = None) -> None:
        if mask is None:
            self.h[:] = self.c[:] = 0.0
        else:
            self.h[mask] = self.c[mask] = 0.0

    def belief(self, obs: np.ndarray, context: np.ndarray) -> np.ndarray:
        """Feed the memory one observation per car; its belief, (cars, belief)."""
        if len(self.h) != len(obs):
            self.h = np.zeros((len(obs), self.units))
            self.c = np.zeros((len(obs), self.units))
        x = np.hstack([obs, context])
        self.h, self.c = lstm_step(self.p, self.h, self.c, x)
        return belief_of(self.p, self.h)

    def act(self, obs: np.ndarray, context: np.ndarray, deterministic: bool = False) -> Any:
        b = self.belief(obs, context).astype(np.float32)
        return self.driver.act(np.hstack([obs, b]), context, deterministic=deterministic)

    def env_actions(self, action: Any) -> np.ndarray:
        return self.driver.env_actions(action)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.driver, name)
