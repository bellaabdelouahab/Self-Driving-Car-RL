"""The driver's memory of past driving: what it saw, did, and got for it.

A driver learns from random steps drawn from here rather than from the latest ones, which are
all alike. When it is full, the newest steps replace the oldest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sdc.drivers.base import Transitions
from sdc.drivers.networks import widen_columns
from sdc.simulator import rewards


class Replay:
    """`controls` is how many numbers an action has; 0 for a driver that picks from a list,
    whose steps also keep their own discount."""

    def __init__(self, capacity: int, obs_size: int, context_size: int, controls: int = 0) -> None:
        self.capacity, self.size, self.next = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_size), np.float32)
        self.next_obs = np.zeros((capacity, obs_size), np.float32)
        self.context = np.zeros((capacity, context_size), np.float32)
        self.action = np.zeros((capacity, controls) if controls else capacity, np.float32)
        # the parts of the reward, kept apart so they can be weighted differently later
        self.terms = np.zeros((capacity, len(rewards.TERMS)), np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.fields = ["obs", "next_obs", "context", "action", "terms", "terminated"]
        if not controls:
            self.action = self.action.astype(np.int32)
            self.discount = np.zeros(capacity, np.float32)
            self.fields.append("discount")

    def add(self, batch: Transitions, discount: np.ndarray | None = None) -> None:
        rows = (self.next + np.arange(len(batch.action))) % self.capacity
        for name in self.fields:
            getattr(self, name)[rows] = discount if name == "discount" else getattr(batch, name)
        self.next = int(rows[-1] + 1) % self.capacity
        self.size = min(self.size + len(rows), self.capacity)

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        rows = rng.integers(self.size, size=n)
        return {name: getattr(self, name)[rows] for name in self.fields}

    def save(self, path: Path) -> None:
        """Oldest first, so loading into a different capacity keeps the newest. Not
        compressed: that took minutes for a big one."""
        if self.size < self.capacity:
            arrays = {name: getattr(self, name)[: self.size] for name in self.fields}
        else:
            arrays = {
                name: np.roll(getattr(self, name), -self.next, axis=0) for name in self.fields
            }
        np.savez(path, **arrays)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            n = min(len(data["action"]), self.capacity)
            for name in self.fields:  # older runs: a narrower context, fewer reward terms
                mine = getattr(self, name)
                mine[:n] = widen_columns(data[name][-n:], mine.shape[-1])
        self.size, self.next = n, n % self.capacity
