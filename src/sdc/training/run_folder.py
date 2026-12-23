"""The folder of a training run, and the parts both trainers share.

settings.json   what the run was started with
train.csv       how training went, a row every `log_every` steps
eval.csv        the exams (evaluate.py)
best.keras      the driver with the best exam so far
episodes/       the exams' drives, to watch in the app
checkpoint/     everything needed to go on training
"""

from __future__ import annotations

import csv
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sdc.paths import runs_dir, tracks_dir
from sdc.settings import SettingsError
from sdc.simulator.random_tracks import TrackPool
from sdc.simulator.track import Track
from sdc.training.settings import TrainSettings


def open_run(folder: Path, settings: TrainSettings | None) -> TrainSettings:
    """The settings of the run in `folder`: the saved ones, or `settings` for a new run."""
    saved = folder / "settings.json"
    if saved.exists():
        found = TrainSettings.load(saved)
        if settings is not None and settings != found:
            raise SettingsError(f"{folder} already holds a run with different settings")
        return found
    settings = settings or TrainSettings()
    folder.mkdir(parents=True, exist_ok=True)
    settings.save(saved)
    return settings


def add_row(path: Path, row: dict[str, Any]) -> None:
    """Add a line to a csv file, with the column names first in a new one."""
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


@contextmanager
def new_checkpoint(run: Path) -> Iterator[Path]:
    """A folder to write a checkpoint in. It takes the old one's place only once it is
    complete, so a crash halfway never leaves a broken one."""
    final, new, old = (run / n for n in ("checkpoint", "checkpoint.new", "checkpoint.old"))
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    yield new
    if final.exists():  # Windows can't rename over a folder
        shutil.rmtree(old, ignore_errors=True)
        final.rename(old)
    new.rename(final)
    shutil.rmtree(old, ignore_errors=True)


def last_checkpoint(run: Path) -> Path | None:
    """The checkpoint to go on from, if there is one."""
    final, old = run / "checkpoint", run / "checkpoint.old"
    if not final.exists() and old.exists():
        old.rename(final)  # stopped while swapping
    return final if (final / "trainer.json").exists() else None


def track_file(name: str) -> Path:
    """A saved track by its name in the tracks folder, or a path to one."""
    path = Path(name)
    return path if path.suffix == ".json" else tracks_dir() / f"{name}.track.json"


def training_tracks(s: TrainSettings) -> TrackPool:
    drawn = [Track.load(str(track_file(name))) for name in s.track_files]
    return TrackPool(s.train_tracks, seed=s.seed, settings=s.tracks, extra=drawn)


def exam_tracks(s: TrainSettings) -> list[Track]:
    return TrackPool(s.eval_tracks, seed=s.seed + 10_000, settings=s.tracks).tracks


def run_to_start_from(name: str) -> Path:
    """The run folder `init_from` names, checked to hold a driver."""
    folder = runs_dir() / name
    if not (folder / "checkpoint").is_dir() and not (folder / "best.keras").exists():
        raise SettingsError(f"init_from: no run {name!r} with a checkpoint or best.keras")
    return folder
