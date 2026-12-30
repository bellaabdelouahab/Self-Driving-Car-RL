import numpy as np
import pytest

from sdc.app.clicks import InputRouter
from sdc.app.fields import NumberBox, Pick
from sdc.app.hud import LapTimer, lap_time
from sdc.app.layout import Collapsible, Column, Row, Switch
from sdc.app.menu import KEY_1, KEY_BACKSPACE, KEY_ESCAPE, KEY_H, KEYS_DONE, BottomMenu, Tab
from sdc.app.panels import GOALS
from sdc.app.scrolling import ScrollBox
from sdc.app.welcome import Welcome
from sdc.app.widgets import PAD, ROW, Button, Label, Rect, Slider, Toggle


def test_rect_contains_its_edges_once():
    r = Rect(10, 20, 30, 40)
    assert r.contains(10, 20) and r.contains(39.9, 59.9)
    assert not r.contains(40, 30) and not r.contains(20, 60)


def test_column_stacks_top_down_and_scales():
    a, b = Button("a"), Button("b")
    col = Column(a, b, gap=10)
    for ui in (1.0, 2.0):
        _, h = col.measure(ui)
        assert h == pytest.approx((2 * ROW + 10) * ui)
        col.place(0, 0, 200, h, ui)
        assert a.rect.y > b.rect.y  # first child on top (y is up)
        assert a.rect.w == b.rect.w == 200
        assert b.rect.y == 0 and a.rect.y + a.rect.h == pytest.approx(h)


def test_row_shares_width_and_hit_finds_the_child():
    clicks = []
    a, b = (
        Button("short", lambda: clicks.append("a")),
        Button("much longer", lambda: clicks.append("b")),
    )
    row = Row(a, b, gap=0)
    row.place(0, 0, 300, ROW, 1.0)
    assert a.rect.w < b.rect.w
    assert a.rect.w + b.rect.w == pytest.approx(300)
    assert row.hit(1, 1) is a and row.hit(299, 1) is b
    assert row.hit(1, ROW + 1) is None
    row.hit(299, 1).press(299, 1)
    assert clicks == ["b"]
    assert Column(Label("text")).hit(1, 1) is None  # labels don't take clicks


def test_toggle_and_slider():
    seen = []
    t = Toggle("x", on_change=seen.append)
    t.press(0, 0)
    t.press(0, 0)
    assert seen == [True, False]

    s = Slider("crash", 0.0, 20.0, 10.0, seen.append, step=0.5)
    s.place(0, 0, 200, ROW, 1.0)
    bar = s.bar()
    assert bar.x >= 100 and bar.x + bar.w <= 200  # the right half, knob room at both ends
    before = len(seen)
    s.press(bar.x + bar.w / 2, 5)  # the middle is the value it already has: nothing reported
    assert s.value == 10.0 and len(seen) == before
    s.drag(bar.x + bar.w * 0.75, 5)
    assert s.value == 15.0 and seen[-1] == 15.0
    s.drag(-50, 5)  # dragging past the end clamps
    assert s.value == 0.0
    s.drag(1e6, 5)
    assert s.value == 20.0


def test_router_order_and_mouse_capture():
    log = []

    class Layer:
        def __init__(self, name, takes):
            self.name, self.takes = name, takes

        def on_mouse_press(self, *args):
            log.append((self.name, "press"))
            return self.takes

        def on_mouse_drag(self, *args):
            log.append((self.name, "drag"))

        def on_mouse_release(self, *args):
            log.append((self.name, "release"))

    class Keys:
        def on_key_press(self, symbol, mods):
            log.append(("keys", symbol))
            return True

    router = InputRouter(Layer("menu", False), Layer("camera", True), Keys())
    assert router.dispatch("on_mouse_press", 0, 0, 1, 0)
    router.dispatch("on_mouse_drag", 5, 5, 5, 5, 1, 0)
    router.dispatch("on_mouse_release", 5, 5, 1, 0)
    # the menu passed, the camera took the press and got the drag and release that followed
    assert log == [
        ("menu", "press"),
        ("camera", "press"),
        ("camera", "drag"),
        ("camera", "release"),
    ]
    assert router.dispatch("on_key_press", 42, 0) and log[-1] == ("keys", 42)
    assert not router.dispatch("on_text", "a")  # nobody handles it


def make_menu():
    hits = []
    tabs = [Tab(name, Column(Button(name, lambda n=name: hits.append(n)))) for name in "ABC"]
    menu = BottomMenu(tabs)
    menu.layout(800, 600, 1.0)
    return menu, hits


def test_menu_keys_open_one_panel_at_a_time():
    menu, _ = make_menu()
    assert menu.on_key_press(KEY_1 + 1, 0) and menu.open == 1
    assert menu.buttons[1].active and not menu.buttons[0].active
    menu.on_key_press(KEY_1, 0)
    assert menu.open == 0  # switching closes the other
    menu.on_key_press(KEY_1, 0)
    assert menu.open is None  # the same key closes it
    assert not menu.on_key_press(KEY_1 + 3, 0)  # only as many keys as tabs
    menu.on_key_press(KEY_1 + 2, 0)
    assert menu.on_key_press(KEY_ESCAPE, 0) and menu.open is None
    assert not menu.on_key_press(KEY_ESCAPE, 0)  # nothing open: Esc is someone else's


def test_menu_clicks():
    menu, hits = make_menu()
    tab = menu.buttons[2].rect
    assert menu.on_mouse_press(tab.x + 1, tab.y + 1, 1, 0) and menu.open == 2
    panel = menu.panel
    assert panel is not None and panel.rect.y >= menu.height()  # above the bar
    inner = panel.body.items[0].rect
    assert menu.on_mouse_press(inner.x + 1, inner.y + 1, 1, 0) and hits == ["C"]
    assert menu.on_mouse_press(panel.rect.x + 1, panel.rect.y + 1, 1, 0)  # panel background
    assert menu.open == 2
    assert menu.on_mouse_press(790, 590, 1, 0) and menu.open is None  # outside closes it
    assert not menu.on_mouse_press(790, 590, 1, 0)  # and now the world gets the click


def test_a_pinned_panel_stays_and_moves_out_of_the_way():
    menu, _ = make_menu()
    drawing = [False]
    menu.pinned = lambda: drawing[0]
    menu.show("B")
    drawing[0] = True
    menu.refresh_panel()
    panel = menu.panel
    assert panel is not None and panel.rect.y + panel.rect.h >= 589  # docked at the top
    assert not menu.on_mouse_press(100, 300, 1, 0)  # the world gets clicks outside it
    assert not menu.on_key_press(KEY_ESCAPE, 0)  # and Esc
    assert menu.open == 1
    drawing[0] = False
    assert menu.on_mouse_press(100, 300, 1, 0) and menu.open is None


def test_panel_stays_inside_a_small_window():
    menu, _ = make_menu()
    menu.layout(200, 150, 2.0)
    menu.toggle(2)
    r = menu.panel.rect
    assert r.x >= 0 and r.x + r.w <= 200


def test_menu_tabs_on_the_right_and_show_by_name():
    tabs = [Tab(n, Column(Button(n))) for n in "AB"] + [Tab("Z", Column(Button("z")), right=True)]
    menu = BottomMenu(tabs)
    menu.layout(800, 600, 1.0)
    a, z = menu.buttons[0].rect, menu.buttons[2].rect
    assert a.x == pytest.approx(PAD) and z.x + z.w == pytest.approx(800 - PAD)
    menu.show("Z")
    assert menu.open == 2 and menu.panel.rect.x + menu.panel.rect.w <= 800
    menu.show("Z")  # already open: stays open
    assert menu.open == 2


def test_a_tall_panel_stays_under_the_bar_at_the_top():
    body = Column(*(Button(str(i)) for i in range(16)))
    menu = BottomMenu([Tab("A", body)])
    menu.keep_clear = Rect(0, 550, 640, 50)
    menu.layout(1000, 600, 1.0)
    menu.toggle(0)
    r = menu.panel.rect
    assert r.y + r.h < 550 and r.x + r.w <= 1000


def open_menu(*fields):
    menu = BottomMenu([Tab("A", Column(*fields))])
    menu.layout(1000, 600, 1.0)
    menu.toggle(0)
    return menu


def click(menu, rect):
    menu.on_mouse_press(rect.x + rect.w / 2, rect.y + rect.h / 2, 1, 0)
    menu.on_mouse_release()


def test_a_drop_down_reports_picks_but_not_syncs():
    seen = []
    pick = Pick("Goal", ["Race", "Smooth", "Drift"], 0, seen.append)
    menu = open_menu(pick)
    click(menu, pick.box())
    assert menu.list is not None and pick.busy
    r = menu.list.rect
    assert r.y >= menu.height() and r.y + r.h <= 600  # on screen, clear of the bar
    click(menu, menu.list.options[2].rect)
    assert seen == [2] and pick.shown() == "Drift" and menu.list is None and not pick.busy
    pick.set(1)  # changed elsewhere: shown, not reported
    assert seen == [2] and pick.shown() == "Smooth"


def test_a_click_beside_a_drop_down_only_closes_the_list():
    pick = Pick("Goal", ["Race", "Smooth"])
    menu = open_menu(pick)
    click(menu, pick.box())
    menu.on_mouse_press(5, 590, 1, 0)
    assert menu.list is None and menu.panel is not None
    click(menu, pick.box())
    menu.on_key_press(KEY_ESCAPE, 0)
    assert menu.list is None and menu.panel is not None


def test_a_number_can_be_typed():
    seen = []
    cars = NumberBox("Cars", 1, 256, 16, seen.append)
    menu = open_menu(cars)
    click(menu, cars.box())
    assert menu.on_key_press(KEY_1, 0) and menu.panel is not None  # not the first tab's key now
    menu.on_text("1x2")
    menu.on_text_motion(KEY_BACKSPACE)
    menu.on_text("00")
    menu.on_key_press(KEYS_DONE[1], 0)
    assert seen == [100] and cars.shown() == "100"
    click(menu, cars.box())
    menu.on_text("999")
    menu.close()  # leaving it keeps what was typed, as far as it goes
    assert seen == [100, 256]
    menu.toggle(0)
    click(menu, cars.box())
    menu.on_text("7")
    menu.on_key_press(KEY_ESCAPE, 0)
    assert seen == [100, 256] and cars.shown() == "256"


def test_collapsible_grows_and_hides_its_body():
    toggled = []
    inner = Button("weights")
    fold = Collapsible("advanced", Column(inner), lambda: toggled.append(1))
    closed = fold.measure(1.0)[1]
    assert inner not in list(fold.walk())
    fold.header.press(0, 0)
    assert fold.open and toggled == [1] and fold.measure(1.0)[1] > closed
    fold.place(0, 0, 300, fold.measure(1.0)[1], 1.0)
    assert fold.hit(inner.rect.x + 1, inner.rect.y + 1) is inner
    fold.header.press(0, 0)
    assert not fold.open and fold.measure(1.0)[1] == closed


def test_welcome_choices_keys_and_dismissal():
    picked, closed = [], []
    choices = [(t, "about it", lambda t=t: picked.append(t)) for t in ("watch", "drive", "teach")]
    w = Welcome(choices, lambda: closed.append(1))
    w.layout(1200, 800, 1.0)
    card = w.cards[1].rect
    assert w.box.contains(card.x, card.y) and w.box.contains(card.x + card.w - 1, card.y)
    assert w.on_mouse_press(card.x + 5, card.y + 5, 1, 0)
    assert picked == ["drive"] and not w.visible and closed == [1]
    assert not w.on_mouse_press(card.x + 5, card.y + 5, 1, 0)  # gone: clicks pass through

    w = Welcome(choices, lambda: closed.append(2))
    w.layout(1200, 800, 1.0)
    assert w.on_key_press(KEY_1 + 2, 0) and picked[-1] == "teach" and not w.visible
    w = Welcome(choices, lambda: closed.append(3))
    w.layout(1200, 800, 1.0)
    assert w.on_mouse_press(w.box.x + 2, w.box.y + 2, 1, 0) and w.visible  # its own background
    assert w.on_key_press(KEY_ESCAPE, 0) and not w.visible and closed[-1] == 3
    assert not w.on_key_press(KEY_ESCAPE, 0)  # then Esc is someone else's again


def test_lap_timer_times_whole_laps_and_restarts():
    t = LapTimer()
    t.update(np.array([0.0, 0.5]), 0.0, key="a")
    t.update(np.array([0.9, 0.95]), 9.0, key="a")
    assert t.best_lap(0) is None and t.current(0, 9.0) == pytest.approx(9.0)
    t.update(np.array([1.05, 0.1]), 10.0, key="a")  # car 0 finished a lap, car 1 started over
    assert t.best_lap(0) == pytest.approx(10.0) and t.best_lap(1) is None
    assert t.current(0, 12.0) == pytest.approx(2.0) and t.current(1, 12.0) == pytest.approx(2.0)
    t.update(np.array([2.0, 0.2]), 18.0, key="a")
    assert t.best_lap(0) == pytest.approx(8.0)  # the faster lap
    t.update(np.array([0.0, 0.0]), 0.0, key="b")  # something else on show
    assert t.best_lap(0) is None
    assert lap_time(83.25) == "1:23.2" and lap_time(None) == "--"


def test_goal_presets_are_valid_and_race_matches_the_race_settings():
    for weights, _ in GOALS.values():
        weights.validate()
    race = GOALS["Race"][0]
    assert (race.progress, race.speed, race.time, race.crash, race.drift) == (1, 0.5, 0.05, 10, 0)
    assert GOALS["Smooth"][0].jerk > race.jerk and GOALS["Smooth"][0].g_force > race.g_force
    assert GOALS["Drift"][0].drift > 0


def test_a_panel_too_tall_for_the_window_scrolls():
    buttons = [Button(str(i)) for i in range(30)]
    menu = BottomMenu([Tab("A", Column(*buttons))])
    menu.layout(800, 400, 1.0)
    menu.toggle(0)
    panel = menu.panel
    assert panel.rect.y + panel.rect.h <= 400 and panel.box.overflow > 0
    last = buttons[-1].rect
    assert menu.widget_at(last.x + 1, last.y + 1) is None  # out of sight: not clickable
    x, y = panel.rect.x + 5, panel.rect.y + 5
    assert menu.on_mouse_scroll(x, y, 0, -100)  # far down: stops at the end
    settle(menu)
    assert panel.box.scroll == panel.box.overflow
    last = buttons[-1].rect
    assert panel.box.view.contains(last.x + 1, last.y + 1)
    assert menu.widget_at(last.x + 1, last.y + 1) is buttons[-1]
    assert not menu.on_mouse_scroll(790, 390, 0, 1)  # outside the panel: the camera zooms


def settle(menu):
    while menu.panel.glide(0.05):
        pass


def scrolling_menu(tall=100):
    buttons = [Button(str(i)) for i in range(30)]
    inner = ScrollBox(Column(*buttons), tall)
    menu = BottomMenu([Tab("A", Column(inner, *[Button("more") for _ in range(20)]))])
    menu.layout(800, 400, 1.0)
    menu.toggle(0)
    return menu, inner, buttons


def test_the_scroll_bar_can_be_dragged():
    menu, inner, _ = scrolling_menu()
    handle = inner.handle()
    x, y = handle.x + 2, handle.y + handle.h - 3
    menu.on_mouse_press(x, y, 1, 0)
    assert inner.scroll == 0  # grabbing it doesn't make it jump
    menu.on_mouse_drag(x, y - 20)
    assert 0 < inner.scroll < inner.overflow
    menu.on_mouse_drag(x + 50, y - 900)  # the mouse may leave it
    assert inner.scroll == inner.overflow
    menu.on_mouse_release()
    menu.on_mouse_press(x, inner.rect.y + inner.rect.h - 1, 1, 0)  # beside it: jumps there
    assert inner.scroll == 0


def test_the_wheel_scrolls_the_list_first_and_then_the_panel():
    menu, inner, _ = scrolling_menu()
    x, y = inner.rect.x + 5, inner.rect.y + 5
    menu.on_mouse_scroll(x, y, 0, -100)
    assert inner.scroll == 0  # it glides there
    settle(menu)
    assert inner.scroll == inner.overflow and menu.panel.box.scroll == 0
    menu.on_mouse_scroll(x, y, 0, -1)
    settle(menu)
    assert menu.panel.box.scroll > 0


def test_a_scrolling_list_can_show_any_of_its_rows():
    _, inner, buttons = scrolling_menu()
    for button in (buttons[20], buttons[3]):
        inner.reveal(button)
        r, v = button.rect, inner.view
        assert v.y - 0.01 <= r.y and r.y + r.h <= v.y + v.h + 0.01


def test_switch_shows_one_child_and_reports_changes():
    a, b = Button("a"), Button("bbbbbbbbbbbb")
    sw = Switch(a, b)
    assert list(sw.children()) == [a] and not sw.show(0)
    assert sw.show(1) and list(sw.children()) == [b]
    assert sw.measure(1.0) == b.measure(1.0)


def test_menu_h_opens_help_and_icon_only_tabs_have_no_text():
    tabs = [Tab("Watch", Column(Button("x")), icon="watch")]
    tabs.append(Tab("Help", Column(Label("keys")), right=True, icon="help", icon_only=True))
    menu = BottomMenu(tabs)
    menu.layout(800, 600, 1.0)
    assert menu.buttons[1].text == "" and menu.buttons[0].text == "Watch"
    assert menu.buttons[1].rect.w < menu.buttons[0].rect.w
    assert menu.on_key_press(KEY_H, 0) and menu.open == 1
