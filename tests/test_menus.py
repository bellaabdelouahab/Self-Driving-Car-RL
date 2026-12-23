"""The bar that reads "this driver, this car, this track: watch, drive or train"."""

from types import SimpleNamespace

import pytest

from sdc.app.layout import Column
from sdc.app.menu import BottomMenu, Tab
from sdc.app.panels.driver import DriverList, laps_per_minute
from sdc.app.panels.train import GOALS
from sdc.app.widgets import Button, PickButton
from sdc.training.library import install_builtin, list_runs


@pytest.fixture
def runs_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SDC_DATA_DIR", str(tmp_path))
    folder = tmp_path / "runs"
    folder.mkdir()
    install_builtin(folder)
    return folder


def window(name=""):
    picked = []
    return SimpleNamespace(
        driver_name=name, loader=SimpleNamespace(name=""), pick_driver=picked.append, picked=picked
    )


def test_the_bar_shows_what_is_picked():
    driver = {"name": "racer"}
    tabs = [Tab("Driver", Column(), picked=lambda: driver["name"]), Tab("Watch", Column())]
    menu = BottomMenu(tabs)
    menu.layout(1280, 860, 1.0)
    pick, watch = menu.buttons
    assert isinstance(pick, PickButton) and pick.text == "racer"
    driver["name"] = "a much longer name"
    menu.update()
    assert pick.text == "a much longer name"
    menu.layout(1280, 860, 1.0)
    assert watch.rect.x >= pick.rect.x + pick.rect.w


def test_a_mode_starts_when_its_button_is_clicked():
    started = []
    menu = BottomMenu([Tab("Watch", Column(), on_open=lambda: started.append("watch"))])
    menu.buttons[0].press(0, 0)
    assert started == ["watch"] and menu.open is None  # it's up to the mode to open its panel
    menu.show("Watch")
    menu.buttons[0].press(0, 0)  # a click on the open one closes it
    assert started == ["watch"] and menu.open is None


def test_the_driver_list_marks_and_picks(runs_folder):
    w = window("racer")
    drivers = DriverList(w)
    names = [r.name for r in drivers.runs]
    assert sorted(names) == ["adaptive", "all-rounder", "drifter", "quick", "racer", "steady"]
    drivers.mark()
    active = [b.text for b in drivers.items if isinstance(b, Button) and b.active]
    assert active == ["racer"]
    drivers.items[names.index("steady")].press(0, 0)
    assert [r.name for r in w.picked] == ["steady"]


def test_a_new_driver_joins_the_list(runs_folder):
    drivers = DriverList(window())
    assert not drivers.look()
    (runs_folder / "racer").rename(runs_folder / "mine")
    assert drivers.look() and "mine" in [r.name for r in drivers.runs]


def test_scores_compare_whatever_the_length_of_the_exams(runs_folder):
    scores = {r.name: float(laps_per_minute(r).split()[0]) for r in list_runs(runs_folder)}
    assert scores["steady"] < scores["all-rounder"] < scores["racer"] < 5


def test_the_goals_are_valid():
    assert list(GOALS) == ["Race", "Smooth", "Drift"]
    assert GOALS["Drift"][0].drift > 0 == GOALS["Race"][0].drift
