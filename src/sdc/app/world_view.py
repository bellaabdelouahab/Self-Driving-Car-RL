"""Draws the world: the track, what stands on it, the cars and what they sense.

Places are in metres in the simulator and in pixels on screen; the camera converts.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
import pyglet
from PIL import Image, ImageFilter
from pyglet import shapes
from pyglet.math import Mat4, Vec3

from sdc.app.camera import Camera
from sdc.app.props import (
    image_scale,
    pick,
    prop_image,
    shadow_image,
    shadow_offset,
    walking_frame,
)
from sdc.app.scene import Scene
from sdc.app.themes import Baked, Theme, bake
from sdc.app.track_lines import GRAIN_METRES, Lines, grain_picture
from sdc.app.tyre_marks import TyreMarks
from sdc.simulator.car import Car
from sdc.simulator.env import BatchedEnv
from sdc.simulator.geometry import Array
from sdc.simulator.track import Track

AROUND = 200.0  # metres of grain around the track, further than you can see
BEAM = (80, 220, 255)
SHADOWS = pyglet.graphics.Group(order=0)  # obstacle shadows, under every obstacle
SKETCH_PIXELS = 400_000  # a rough picture of a new track, shown until the sharp one is painted
TRACK_CACHE = 8  # track images kept, so going back to one doesn't redraw it


def car_texture(car: Car) -> tuple[pyglet.image.AbstractImage, tuple[float, float, float, float]]:
    """The car image with a soft shadow, plus the car's own opaque box (x, y, w, h) in image
    pixels, y up; the shadow lies outside the box, so the footprint is unchanged."""
    img = Image.open(car.image_path).convert("RGBA")
    if car.profile.image_forward == "right":
        img = img.rotate(90, expand=True)
    pad = max(img.size) // 10
    padded = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad))
    padded.paste(img, (pad, pad))
    img = padded
    shadow = img.getchannel("A").filter(ImageFilter.GaussianBlur(pad / 3))
    shadow = shadow.point(lambda a: a * 0.5)
    alpha = np.asarray(img)[:, :, 3] > car.profile.footprint_alpha * 255
    under = Image.new("RGBA", img.size, (0, 0, 0, 0))
    under.putalpha(shadow)
    img = Image.alpha_composite(under, img)
    rows, cols = np.nonzero(alpha)
    h = img.height
    r0, r1, c0, c1 = int(np.min(rows)), int(np.max(rows)), int(np.min(cols)), int(np.max(cols))
    box = (c0, h - 1 - r1, c1 - c0 + 1, r1 - r0 + 1)
    raw = pyglet.image.ImageData(img.width, img.height, "RGBA", img.tobytes(), -img.width * 4)
    return raw, tuple(float(v) for v in box)  # type: ignore[return-value]


def mipmapped(rgba: np.ndarray) -> pyglet.image.Texture:
    """A texture from (rows, cols, 4) uint8, row 0 at the bottom, with mipmaps."""
    rows, cols = rgba.shape[:2]
    # ImageData.get_mipmapped_texture builds the mipmaps before uploading the pixels, which
    # some drivers refuse; upload first, then build them
    texture = pyglet.image.ImageData(cols, rows, "RGBA", rgba.tobytes()).get_texture()
    gl = pyglet.gl
    gl.glBindTexture(texture.target, texture.id)
    gl.glGenerateMipmap(texture.target)
    gl.glTexParameteri(texture.target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
    return texture


class RoadLines:
    """The painted lines of a track (track_lines.py) on the graphics card, over a fine grain."""

    def __init__(self, track: Track, theme: Theme, grain: Any) -> None:
        self.batch = pyglet.graphics.Batch()
        gl = pyglet.gl
        blend = (gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        walls = np.vstack([track.left_wall, track.right_wall])
        (x0, y0), (x1, y1) = walls.min(axis=0) - AROUND, walls.max(axis=0) + AROUND
        program = pyglet.sprite.get_default_shader()
        group: Any = pyglet.sprite.SpriteGroup(grain, *blend, program, pyglet.graphics.Group(0))
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        program.vertex_list_indexed(
            4,
            gl.GL_TRIANGLES,
            [0, 1, 2, 0, 2, 3],
            self.batch,
            group,
            position=("f", [v for x, y in corners for v in (x, y, 0)]),
            tex_coords=(
                "f",
                [v for x, y in corners for v in (x / GRAIN_METRES, y / GRAIN_METRES, 0)],
            ),
            colors=("Bn", (255,) * 16),
            translate=("f", (0,) * 12),
            scale=("f", (1,) * 8),
            rotation=("f", (0,) * 4),
        )
        points, colors, triangles = Lines(track, theme).triangles()
        if not len(points):
            return
        program = pyglet.shapes.get_default_shader()
        group = pyglet.shapes._ShapeGroup(*blend, program, pyglet.graphics.Group(1))
        program.vertex_list_indexed(
            len(points),
            gl.GL_TRIANGLES,
            triangles.ravel().tolist(),
            self.batch,
            group,
            position=("f", points.ravel().tolist()),
            translation=("f", (0,) * 2 * len(points)),
            zposition=("f", (0,) * len(points)),
            rotation=("f", (0,) * len(points)),
            colors=("Bn", colors.ravel().tolist()),
        )


class WorldView:
    def __init__(self, car: Car, theme: Theme) -> None:
        self.theme = theme
        self.show_sensors = True
        # track image by (track, theme, slippery patches): texture, origin, metres per pixel
        self.track_images: dict[tuple[str, ...], tuple[Any, np.ndarray, float]] = {}
        self.painter = ThreadPoolExecutor(1, thread_name_prefix="painter")
        self.painting: tuple[tuple[str, ...], Future[Baked]] | None = None
        self.track_batch = pyglet.graphics.Batch()
        self.lines: RoadLines | None = None
        self.grain = mipmapped(grain_picture())
        gl = pyglet.gl
        for side in (gl.GL_TEXTURE_WRAP_S, gl.GL_TEXTURE_WRAP_T):
            gl.glTexParameteri(self.grain.target, side, gl.GL_REPEAT)
        self.prop_batch = pyglet.graphics.Batch()
        self.tyre_marks = TyreMarks()
        self.props: list[tuple[pyglet.sprite.Sprite, pyglet.sprite.Sprite]] = []  # shadow, prop
        self.prop_keys: list[tuple[str, int]] = []
        self.prop_textures: dict[tuple[str, int, bool], Any] = {}
        self.prop_yaw = np.zeros(0)
        self.car_batch = pyglet.graphics.Batch()
        self.cars: list[pyglet.sprite.Sprite] = []
        self.beams: list[shapes.Line] = []
        self.hits: list[shapes.Circle] = []
        # the watched car is drawn over the others
        self.behind, self.in_front = pyglet.graphics.Group(0), pyglet.graphics.Group(1)
        self.use_car(car)

    def use_car(self, car: Car) -> None:
        self.params = car.params()
        self.texture, self.box = car_texture(car)
        bx, by, bw, bh = self.box
        self.texture.anchor_x, self.texture.anchor_y = int(bx + bw / 2), int(by + bh / 2)
        for sprite in self.cars:
            sprite.delete()
        self.cars = []

    def use_track(self, track: Track, patches: Array) -> None:
        """Show the track with its slippery patches. It is painted once, in the background,
        since a big one takes seconds; until then a rough sketch of it shows."""
        self.tyre_marks.clear()
        self.lines = RoadLines(track, self.theme, self.grain)
        r, g, b = (c / 255 for c in self.theme.background)
        pyglet.gl.glClearColor(r, g, b, 1.0)
        if self.painting is not None:
            self.painting[1].cancel()
            self.painting = None
        key = (track.spec.content_hash(), self.theme.name, patches.tobytes().hex())
        if key in self.track_images:
            self._show_road(*self.track_images[key])
            return
        sketch = bake(track, self.theme, patches, SKETCH_PIXELS, scenery=False)
        self._show_road(mipmapped(sketch.rgba), sketch.origin, sketch.pixel)
        self.painting = key, self.painter.submit(bake, track, self.theme, patches)

    def _take_painting(self) -> None:
        """Swap the sketch for the sharp picture once it's painted."""
        if self.painting is None or not self.painting[1].done():
            return
        key, painted = self.painting[0], self.painting[1].result()
        self.painting = None
        self.track_images[key] = (mipmapped(painted.rgba), painted.origin, painted.pixel)
        while len(self.track_images) > TRACK_CACHE:
            self.track_images.pop(next(iter(self.track_images)))
        self._show_road(*self.track_images[key])

    def _show_road(self, texture: Any, origin: np.ndarray, pixel: float) -> None:
        self.track_batch = pyglet.graphics.Batch()
        self.road = pyglet.sprite.Sprite(texture, batch=self.track_batch)
        self.road.position = (float(origin[0]), float(origin[1]), 0)
        self.road.scale = pixel

    def set_sensors(self, on: bool) -> None:
        self.show_sensors = on
        for shape in (*self.beams, *self.hits):
            shape.visible = on

    def draw(
        self, window: Any, scene: Scene, focus: int, camera: Camera, env: BatchedEnv | None
    ) -> None:
        """`env` is where the obstacles are, when the cars on show are in it."""
        self._take_painting()
        window.view = metres_to_pixels(camera, window.width, window.height)
        self.track_batch.draw()
        if self.lines is not None:
            self.lines.batch.draw()
        slide = 0.0 if scene.slide is None else float(scene.slide[focus])
        x, y, yaw = (float(v[focus]) for v in (scene.x, scene.y, scene.yaw))
        self.tyre_marks.follow(x, y, yaw, slide, self.params)
        self.tyre_marks.draw()
        self._draw_obstacles(env)
        window.view = Mat4()
        self._match_cars(scene)
        self._place_beams(scene, focus, camera)
        self._place_cars(scene, focus, camera)
        self.car_batch.draw()

    # --- obstacles ---

    def _prop_texture(self, kind: str, variant: int, shadow: bool = False) -> Any:
        key = (kind, variant, shadow)
        if key not in self.prop_textures:
            texture = mipmapped((shadow_image if shadow else prop_image)(kind, variant))
            texture.anchor_x, texture.anchor_y = texture.width // 2, texture.height // 2
            self.prop_textures[key] = texture
        return self.prop_textures[key]

    def _draw_obstacles(self, env: BatchedEnv | None) -> None:
        """Obstacles as props, sized to the discs the physics collides with. They move and are
        laid out afresh now and then, so this runs every frame."""
        discs = env.discs if env is not None else np.zeros((0, 3))
        self._match_props(len(discs))
        if env is None:
            return
        o = env.settings.obstacles
        walking = o.speed[1] > 0
        now = time.monotonic()
        for slot, k in enumerate(np.argsort(-discs[:, 2], kind="stable")):
            x, y, r = discs[k]
            if walking:
                vx, vy = env.disc_velocity[k]
                speed = math.hypot(vx, vy)
                if speed > 1e-6:
                    self.prop_yaw[k] = math.atan2(vy, vx)
                key = (walking_frame(now + k, speed, r), int(k) % 5)
            else:
                key = (pick(int(k), r, *o.radius, self.theme.props), int(k) % 5)
            shadow, prop = self.props[slot]
            if key != self.prop_keys[slot]:
                prop.image = self._prop_texture(*key)
                shadow.image = self._prop_texture(*key, shadow=True)
                self.prop_keys[slot] = key
            turn, scale = -math.degrees(self.prop_yaw[k]), image_scale(r)
            dx, dy = shadow_offset(r)
            prop.update(x=x, y=y, rotation=turn, scale=scale)
            shadow.update(x=x + dx, y=y + dy, rotation=turn, scale=scale)
        self.prop_batch.draw()

    def _match_props(self, count: int) -> None:
        """A shadow and a prop for every obstacle."""
        while len(self.props) < count:
            # all shadows first, then the props, biggest first so small ones stay on top
            slot = len(self.props)
            shadow = pyglet.sprite.Sprite(
                self._prop_texture("cone", 0, True), batch=self.prop_batch, group=SHADOWS
            )
            group = pyglet.graphics.Group(order=1 + slot)
            prop = pyglet.sprite.Sprite(
                self._prop_texture("cone", 0), batch=self.prop_batch, group=group
            )
            self.props.append((shadow, prop))
            self.prop_keys.append(("cone", 0))
        while len(self.props) > count:
            for sprite in self.props.pop():
                sprite.delete()
            self.prop_keys.pop()
        if len(self.prop_yaw) != count:
            self.prop_yaw = np.arange(count, dtype=np.float64) * 2.39996  # fixed scatter

    # --- cars ---

    def _match_cars(self, scene: Scene) -> None:
        """As many car sprites and sensor beams as the scene has."""
        while len(self.cars) < scene.n:
            self.cars.append(pyglet.sprite.Sprite(self.texture, batch=self.car_batch))
        while len(self.cars) > scene.n:
            self.cars.pop().delete()
        if len(self.beams) == len(scene.angles):
            return
        for shape in (*self.beams, *self.hits):
            shape.delete()
        batch, color = self.car_batch, (*BEAM, 110)
        self.beams = [
            shapes.Line(0, 0, 0, 0, thickness=1, color=color, batch=batch) for _ in scene.angles
        ]
        self.hits = [shapes.Circle(0, 0, 2.5, color=BEAM, batch=batch) for _ in scene.angles]
        self.set_sensors(self.show_sensors)

    def _place_beams(self, scene: Scene, focus: int, camera: Camera) -> None:
        """The LiDAR of the watched car."""
        origin, ends = scene.beams(focus)
        x, y = camera.to_screen(origin)
        for line, hit, (ex, ey) in zip(self.beams, self.hits, camera.to_screen(ends), strict=True):
            line.x, line.y, line.x2, line.y2 = x, y, ex, ey
            hit.position = (ex, ey)

    def _place_cars(self, scene: Scene, focus: int, camera: Camera) -> None:
        _, _, image_width, image_height = self.box  # of the car itself, without its shadow
        p = self.params
        screen = camera.to_screen(np.column_stack([scene.x, scene.y]))
        for k, sprite in enumerate(self.cars):
            sprite.update(
                x=screen[k, 0],
                y=screen[k, 1],
                # the image faces up and sprites turn clockwise
                rotation=90 - math.degrees(scene.yaw[k] + camera.angle),
                scale_x=p.width * camera.scale / image_width,
                scale_y=p.length * camera.scale / image_height,
            )
            # the others are copies of the same driver, faded so the watched one stands out
            watched = k == focus
            group = self.in_front if watched else self.behind
            if sprite.group is not group:
                sprite.group = group
            sprite.opacity = 255 if watched else 85
            sprite.color = (255, 255, 255) if watched else (150, 165, 190)


def metres_to_pixels(camera: Camera, width: int, height: int) -> Mat4:
    """screen = scale x (world - camera centre) + the middle of the window, turned with it."""
    middle = Vec3(width / 2, height / 2, 0)
    centre = Vec3(-float(camera.center[0]), -float(camera.center[1]), 0)
    return (
        Mat4.from_translation(middle)
        @ Mat4.from_rotation(camera.angle, Vec3(0, 0, 1))
        @ Mat4.from_scale(Vec3(camera.scale, camera.scale, 1))
        @ Mat4.from_translation(centre)
    )
