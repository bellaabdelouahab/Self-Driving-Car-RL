"""The bar that reads "this driver, this car, this track: watch, drive or train"."""

from types import SimpleNamespace

import pytest

from sdc.app.driver_card import RATINGS
from sdc.app.layout import Column
from sdc.app.menu import BottomMenu, Control, Tab
from sdc.app.panels.driver import DriverList
from sdc.app.panels.train import GOALS
from sdc.app.widgets import Button, PickButton
from sdc.training.library import install_builtin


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
    assert sorted(names) == [
        "adaptive",
        "all-rounder",
        "careful",
        "drifter",
        "new-drifter",
        "quick",
        "racer",
        "steady",
    ]
    drivers.mark()
    active = [b.text for b in drivers.items if isinstance(b, Button) and b.active]
    assert active == ["Racer"]
    drivers.items[names.index("steady")].press(0, 0)
    assert [r.name for r in w.picked] == ["steady"]


def test_a_new_driver_joins_the_list(runs_folder):
    drivers = DriverList(window())
    assert not drivers.look()
    (runs_folder / "racer").rename(runs_folder / "mine")
    assert drivers.look() and "mine" in [r.name for r in drivers.runs]


def test_every_built_in_driver_says_what_it_is_good_at(runs_folder):
    cards = DriverList(window()).items
    assert [c.text for c in cards][:2] == ["Quick", "Racer"]  # the best all round comes first
    rated = [c for c in cards if not c.about.line.startswith("Test version")]
    assert all(c.about.ratings and len(c.about.ratings) == len(RATINGS) for c in rated)


def test_your_own_driver_says_how_its_tests_went(runs_folder):
    (runs_folder / "steady").rename(runs_folder / "track_b")
    card = DriverList(window()).items[-1]
    assert card.text == "Track b" and card.about.ratings is None
    assert "crashed in" in card.about.line


def test_pause_speed_and_view_work_from_the_bar_with_any_panel_open():
    paused = {"on": False}

    def click():
        paused["on"] = not paused["on"]

    pause = Control("Time", lambda: "Paused" if paused["on"] else "Pause", click, lambda: "pause")
    menu = BottomMenu([Tab("Watch", Column()), Tab("Help", Column(), right=True)], [pause])
    menu.layout(1280, 860, 1.0)
    menu.show("Watch")
    button = menu.control_buttons[0]
    menu.on_mouse_press(button.rect.x + 5, button.rect.y + 5, 1, 0)
    menu.update()
    assert button.text == "Paused" and menu.open == 0


def test_a_narrow_window_drops_words_so_the_bar_never_overlaps():
    speed = Control("Speed", lambda: "as fast as it goes", lambda: None, lambda: "speed")
    driver = Tab("Driver", Column(), picked=lambda: "a driver with a long name")
    menu = BottomMenu([driver, Tab("Watch", Column()), Tab("Drive", Column())], [speed])
    menu.layout(1280, 860, 1.0)
    full = menu.strip.measure(1.0)[0]
    assert not menu.control_buttons[0].compact
    for width, driver_compact in ((full, False), (full * 0.6, True)):
        menu.layout(width, 860, 1.0)
        start, end = menu.strip.gap()
        assert menu.control_buttons[0].compact and start <= end
        assert menu.buttons[0].compact == driver_compact


def test_the_goals_are_valid():
    assert list(GOALS) == ["Race", "Smooth", "Drift"]
    assert GOALS["Drift"][0].drift > 0 == GOALS["Race"][0].drift
