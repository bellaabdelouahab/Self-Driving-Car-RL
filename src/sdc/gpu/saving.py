"""Saving a GPU run, going on with it, and starting a new one from another run's networks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sdc.drivers import sac as keras_sac
from sdc.drivers.networks import fit, widen_rows
from sdc.gpu.sac import State, from_keras
from sdc.settings import SettingsError
from sdc.training.run_folder import run_to_start_from


def saved_part(carry: dict[str, Any]) -> dict[str, Any]:
    """What a checkpoint keeps: everything but the replay, which is too big."""
    kept = {k: v for k, v in carry.items() if k != "replay"}
    return {**kept, "key": jax.random.key_data(kept["key"])}


def write_state(folder: Path, carry: dict[str, Any]) -> None:
    arrays = [np.asarray(v) for v in jax.tree.leaves(saved_part(carry))]
    np.savez(folder / "state.npz", *arrays)


def read_arrays(folder: Path) -> list[np.ndarray]:
    with np.load(folder / "state.npz") as data:
        return [data[f"arr_{i}"] for i in range(len(data.files))]


def read_state(folder: Path, carry: dict[str, Any]) -> dict[str, Any]:
    """The `saved_part` of a checkpoint. `carry` is a new run's, for its structure."""
    like = saved_part(carry)
    arrays = [jnp.asarray(a) for a in widened(read_arrays(folder), like)]
    state = jax.tree.unflatten(jax.tree.structure(like), arrays)
    return {**state, "key": jax.random.wrap_key_data(state["key"])}


def widened(saved: list[np.ndarray], like: Any) -> list[np.ndarray]:
    """The arrays of a checkpoint, made to fit the tree `like`. Runs from before some reward
    terms existed have narrower first layers; the new inputs get zero weights, which changes
    nothing. (They sit at the end of the actor's inputs, before the action in the critics'.)"""
    paths = jax.tree_util.tree_flatten_with_path(like)[0]
    if len(paths) != len(saved):
        raise SettingsError(f"a checkpoint of {len(saved)} arrays doesn't fit {len(paths)}")
    out = []
    for (path, leaf), array in zip(paths, saved, strict=True):
        key = jax.tree_util.keystr(path)
        if array.shape != leaf.shape and key.startswith("['sac']"):
            critic = ".critic" in key or ".target" in key
            array = widen_rows(array, leaf.shape[0], keras_sac.CONTROLS if critic else 0)
        out.append(array)
    return out


def networks_of(name: str, carry: dict[str, Any], player: keras_sac.SAC) -> State:
    """The networks and alpha of the run `name`, in a fresh training state. It may have been
    trained on a GPU or not, or have only its best driver left."""
    folder = run_to_start_from(name)
    checkpoint = folder / "checkpoint"
    st: State = carry["sac"]
    if (checkpoint / "state.npz").exists():
        source = read_state(checkpoint, carry)["sac"]
        parts = ("actor", "critics", "targets", "log_alpha")
        theirs, mine = ({k: getattr(x, k) for k in parts} for x in (source, st))
        shapes = [np.asarray(a) for a in jax.tree.leaves(mine)]
        arrays = [jnp.asarray(a) for a in fit(jax.tree.leaves(theirs), shapes)]
        return st._replace(**jax.tree.unflatten(jax.tree.structure(mine), arrays))
    if (checkpoint / "actor.weights.h5").exists():
        player.warm_start(checkpoint)

        def pair(nets: list[Any], like: Any) -> Any:
            return tuple(from_keras(n.get_weights(), p) for n, p in zip(nets, like, strict=True))

        return st._replace(
            actor=from_keras(player.actor.get_weights(), st.actor),
            critics=pair(player.critics, st.critics),
            targets=pair(player.targets, st.targets),
            log_alpha=jnp.asarray(player.log_alpha.numpy()),
        )
    if (folder / "best.keras").exists():
        player.load_policy(folder / "best.keras")
        return st._replace(actor=from_keras(player.actor.get_weights(), st.actor))
    raise SettingsError(f"init_from: {name!r} has no SAC to start from")
