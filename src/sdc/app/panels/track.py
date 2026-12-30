"""Track: pick one, make a random one or draw your own, and put things on the road."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from sdc.app.fields import Pick
from sdc.app.layout import Column, Row, Switch
from sdc.app.menu import Tab
from sdc.app.panels.common import more, note
from sdc.app.themes import THEMES
from sdc.app.track_drawing import WIDTH_RANGE
from sdc.app.track_picker import TrackPicker
from sdc.app.widgets import FAINT, SMALL, BigButton, Button, Label, Slider

if TYPE_CHECKING:
    from sdc.app.window import Window

ON_THE_ROAD = ["Nothing", "Cones and tyres", "People"]


def obstacle_index(w: Window) -> int:
    o = w.env.settings.obstacles
    if o.per_10m == 0:
        return 0
    return 2 if o.speed[1] > 0 else 1


def track_tab(w: Window) -> Tab:
    pick, update_pick = picking(w)
    draw, update_draw = drawing(w)
    switch = Switch(pick, draw)

    def update() -> None:
        now_drawing = w.draw_tool.active
        panel = w.menu.panels[w.menu.index("Track")]
        panel.title.text = "Drawing a track" if now_drawing else "The track"
        if panel.subtitle is not None:
            panel.subtitle.text = (
                "come back to the start to close it" if now_drawing else about_track(w)
            )
        if switch.show(1 if now_drawing else 0):
            w.menu_changed()
        (update_draw if now_drawing else update_pick)()

    def picked() -> str:
        track = w.scene.track
        name = f"{track.length:.0f} m {'loop' if track.closed else 'road'}"
        return name + ["", ", cones", ", people"][obstacle_index(w)]

    about = "come back to the start to close it"  # the longest line it shows
    return Tab("Track", Column(switch), update, "The track", about, icon="tracks", picked=picked)


def about_track(w: Window) -> str:
    if w.track_status:
        return w.track_status
    if obstacle_index(w) and w.agent is not None:
        return "most drivers never trained with these"
    track = w.scene.track
    return f"a {track.length:.0f} m {'loop' if track.closed else 'open track'}"


def picking(w: Window) -> tuple[Column, Callable[[], None]]:
    picker = TrackPicker(w.tracks, w.pick_track)
    names = [name.capitalize() for name in THEMES]
    now = THEMES.index(w.world.theme.name)
    look = Pick("Look", names, now, lambda i: w.set_theme(THEMES[i]))
    obstacles = Pick("On the road", ON_THE_ROAD, obstacle_index(w), w.set_obstacles)

    def update() -> None:
        if picker.fill():
            w.menu_changed()
        own = w.playback is None and (w.training is None or w.train_tracks == "This one")
        picker.show(w.track_index if own else -1)
        look.set(THEMES.index(w.world.theme.name))
        obstacles.set(obstacle_index(w))

    body = Column(
        picker,
        Row(
            BigButton("Draw my own", w.start_drawing), Button("New random track", w.generate_track)
        ),
        obstacles,
        look,
        more(w, Column(Button("Carry on drawing this track", w.continue_drawing))),
    )
    return body, update


def drawing(w: Window) -> tuple[Column, Callable[[], None]]:
    tool, status = w.draw_tool, note()

    def stroke_do(action: str) -> Callable[[], None]:
        def run() -> None:
            if tool.stroke is not None:
                getattr(tool.stroke, action)()

        return run

    width = Slider("Road width", *WIDTH_RANGE, tool.width, tool.set_width, "{:.1f} m", 0.1)
    save = BigButton("Save track", w.finish_drawing)

    def update() -> None:
        ready = tool.stroke is None or tool.stroke.closed
        save.set_text("Save track" if ready else "Save track (open ends)")
        if width.value != tool.width:  # Shift+wheel changes it too
            width.value = tool.width
            width.refresh()
        status.text = tool.status() or w.track_status or "hold the left mouse button and draw"

    body = Column(
        status,
        save,
        Row(Button("Undo", stroke_do("undo")), Button("Redo", stroke_do("redo"))),
        Row(Button("Close the loop", stroke_do("close")), Button("Cancel", w.cancel_drawing)),
        width,
        Label("Enter saves, Esc cancels, Ctrl+Z undoes", FAINT, size=SMALL),
    )
    return body, update
