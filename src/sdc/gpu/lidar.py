"""`simulator/lidar.py`: sphere-traced beams on every car's track and its obstacles."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from sdc.simulator.lidar import HIT_TOLERANCE, MAX_STEPS, LidarSettings

from .physics import Cars
from .track import Tracks, world_at, wrap


def scan(
    tr: Tracks,
    res: float,
    ls: LidarSettings,
    mount: tuple[float, float],
    angles: jax.Array,
    c: Cars,
    key: jax.Array | None = None,
    half: jax.Array | None = None,
) -> jax.Array:
    """`Lidar.scan` (cars, beams); with `key`, noisy and with dropouts. `half` is what each
    beam covers, for `LidarSettings.wide`."""
    mx, my = mount
    cs, sn = jnp.cos(c.yaw), jnp.sin(c.yaw)
    ox, oy = c.x + cs * mx - sn * my, c.y + sn * mx + cs * my
    angle = c.yaw[:, None] + angles
    dx, dy = jnp.cos(angle), jnp.sin(angle)
    t = c.track[:, None]
    on_the_way = c.discs[:, :0] if ls.wide else c.discs

    def march(carry: tuple[int, jax.Array, jax.Array]) -> tuple[int, jax.Array, jax.Array]:
        i, dist, active = carry
        d = world_at(tr, res, t, ox[:, None] + dx * dist, oy[:, None] + dy * dist, on_the_way)
        active = active & (d > HIT_TOLERANCE)
        dist = jnp.where(active, dist + d, dist)
        over = active & (dist >= ls.max_range)
        return i + 1, jnp.where(over, ls.max_range, dist), active & ~over

    # stops once every beam has hit something, usually well before MAX_STEPS
    start = (0, jnp.zeros_like(angle), jnp.ones(angle.shape, bool))
    going = lambda carry: (carry[0] < MAX_STEPS) & carry[2].any()  # noqa: E731
    d = jnp.maximum(jax.lax.while_loop(going, march, start)[1], 0.0)
    if ls.wide:
        d = jnp.minimum(d, _nearest_disc(ox, oy, angle, half, c.discs))
    if key is None:
        return d
    k1, k2 = jax.random.split(key)
    if ls.noise > 0:
        d = d * (1 + ls.noise * jax.random.normal(k1, d.shape, d.dtype))
    if ls.dropout > 0:
        d = jnp.where(jax.random.uniform(k2, d.shape) < ls.dropout, ls.max_range, d)
    return jnp.clip(d, 0.0, ls.max_range)


def _nearest_disc(ox, oy, angle, half, discs) -> jax.Array:
    """`lidar.nearest_disc`: how far the nearest disc in each beam's sector is (cars, beams)."""
    dx, dy = discs[..., 0] - ox[:, None], discs[..., 1] - oy[:, None]  # (cars, D)
    away = jnp.maximum(jnp.hypot(dx, dy), 1e-6)
    off = wrap(jnp.arctan2(dy, dx)[:, None] - angle[..., None])  # (cars, beams, D)
    size = jnp.arcsin(jnp.minimum(discs[..., 2] / away, 1.0))[:, None]
    inside = jnp.abs(off) <= half[:, None] + size
    gap = jnp.maximum(away - discs[..., 2], 0.0)[:, None]
    return jnp.where(inside, gap, jnp.inf).min(axis=-1)
