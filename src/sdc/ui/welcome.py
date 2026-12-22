"""The start screen: four big choices over the dimmed track. Esc or a click elsewhere closes it.

Like the menu, it's an input layer and needs no window, so it can be tested without a display.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from sdc.ui.widgets import (
    DIM,
    EDGE,
    FAINT,
    FONT,
    GAP,
    PAD,
    PANEL,
    RADIUS,
    SMALL,
    TEXT,
    Card,
    Label,
    Rect,
    Widget,
    _fit,
)

KEY_1, KEY_ESCAPE = 0x31, 0xFF1B
SHADE = (8, 9, 11, 170)
Choice = tuple[str, str, Callable[[], None]]  # title, about, action


class Welcome(Widget):
    def __init__(self, choices: Sequence[Choice], on_close: Callable[[], None]) -> None:
        super().__init__()
        self.on_close = on_close
        self.title = Label("Self-driving cars", TEXT, bold=True, size=2.2 * FONT)
        self.about = Label("Cars that teach themselves to drive. What would you like to do?", DIM)
        self.cards = [
            Card(title, about, self._choose(action), key=str(i + 1))
            for i, (title, about, action) in enumerate(choices)
        ]
        self.footer = Label("Esc, or a click outside, to just look around", FAINT, size=SMALL)
        self.visible = True
        self.box = Rect()
        self.over: Widget | None = None

    def _choose(self, action: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            self.close()
            action()

        return run

    def close(self) -> None:
        if self.visible:
            self.visible = False
            self.delete()
            self.on_close()

    def children(self) -> Sequence[Widget]:
        return (self.title, self.about, *self.cards, self.footer)

    def layout(self, width: float, height: float, ui: float) -> None:
        self.place(0, 0, width, height, ui)

    def place(self, x: float, y: float, w: float, h: float, ui: float) -> None:
        super().place(x, y, w, h, ui)
        gap, pad = 2 * GAP * ui, 3 * PAD * ui
        cw = max(c.measure(ui)[0] for c in self.cards)
        ch = max(c.measure(ui)[1] for c in self.cards)
        cols = 2
        rows = (len(self.cards) + cols - 1) // cols
        th, ah, fh = (lbl.measure(ui)[1] for lbl in (self.title, self.about, self.footer))
        inner_w = max(cols * cw + gap, self.about.measure(ui)[0])
        cw = (inner_w - gap) / cols
        inner_h = th + ah + 2 * gap + rows * ch + (rows - 1) * gap + gap + fh
        bw, bh = min(inner_w + 2 * pad, w - 2 * PAD * ui), min(inner_h + 2 * pad, h)
        self.box = Rect((w - bw) / 2, (h - bh) / 2, bw, bh)
        left, top = self.box.x + pad, self.box.y + bh - pad
        top -= th
        self.title.place(left, top, inner_w, th, ui)
        top -= ah
        self.about.place(left, top, inner_w, ah, ui)
        top -= 2 * gap
        for i, card in enumerate(self.cards):
            row, col = divmod(i, cols)
            card.place(left + col * (cw + gap), top - (row + 1) * ch - row * gap, cw, ch, ui)
        self.footer.place(left, self.box.y + pad, inner_w, fh, ui)

    def make(self) -> None:
        self._rect(SHADE, order=-3)
        radius = RADIUS * 2 * self.ui
        self._rect(EDGE, order=-2, radius=radius + self.ui)
        self._rect(PANEL, order=-1, radius=radius)

    def refresh(self) -> None:
        if self.built:
            shade, edge, face = self.shapes
            _fit(shade, self.rect)
            _fit(edge, self.box)
            _fit(face, self.box, inset=max(self.ui, 1))

    # --- input layer: while it's up, it has the mouse and keyboard ---

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        if not self.visible:
            return False
        if KEY_1 <= symbol < KEY_1 + len(self.cards):
            self.cards[symbol - KEY_1].press(0, 0)
        elif symbol == KEY_ESCAPE:
            self.close()
        return True

    def on_mouse_motion(self, x: float, y: float, *_: Any) -> bool:
        if not self.visible:
            return False
        found = next((c for c in self.cards if c.rect.contains(x, y)), None)
        if found is not self.over:
            if self.over is not None:
                self.over.set_state(hovered=False)
            if found is not None:
                found.set_state(hovered=True)
            self.over = found
        return True

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int) -> bool:
        if not self.visible:
            return False
        card = next((c for c in self.cards if c.rect.contains(x, y)), None)
        if card is not None:
            card.press(x, y)
        elif not self.box.contains(x, y):
            self.close()
        return True

    def on_mouse_scroll(self, *_: Any) -> bool:
        return self.visible
