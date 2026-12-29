#!/usr/bin/env python3
"""Worlds the tracker was never tuned on. Run rarely, and tune nothing against them.

  python heldout.py --seed 300 --seeds 2 --out runs_heldout
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import track_sim as T


def floor(rgb1, rgb2, mark=mujoco.mjtMark.mjMARK_NONE, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, shine=None, random=0.0):
    def edit(spec):
        texture = next(x for x in spec.textures if x.name == "groundplane")
        texture.builtin = builtin
        texture.rgb1, texture.rgb2 = rgb1, rgb2
        texture.mark = mark
        texture.markrgb = rgb2
        texture.random = random
        material = next(x for x in spec.materials if x.name == "groundplane")
        if shine is not None:
            material.reflectance = shine

    return edit


WOOD = floor([0.45, 0.3, 0.18], [0.32, 0.2, 0.1], mujoco.mjtMark.mjMARK_RANDOM, shine=0.05, random=0.25)
PLAIN = floor([0.6, 0.6, 0.62], [0.6, 0.6, 0.62], shine=0.3)
CARPET = floor([0.3, 0.12, 0.12], [0.18, 0.08, 0.08], mujoco.mjtMark.mjMARK_RANDOM, shine=0.0, random=0.6)
TILE = floor([0.8, 0.8, 0.76], [0.55, 0.55, 0.5], mujoco.mjtMark.mjMARK_EDGE, mujoco.mjtBuiltin.mjBUILTIN_CHECKER, shine=0.4)


def stop_and_go(t):
    """Moves, rests for under the 3 s that end a target, moves again."""
    u = np.clip(t, 0, 3) + np.clip(t - 5, 0, 7)
    return np.array([1.0 + 0.2 * np.sin(0.7 * u), 0.5 * np.sin(0.9 * u), 0.12])


def pulsing_light(model, t):
    model.light_diffuse[:] = 0.55 + 0.3 * np.sin(1.3 * t)


def walking_shape(geom):
    def change(model, t):
        phase = np.sin(4.0 * t)
        model.geom_size[geom] = [0.05 + 0.02 * phase, 0.09 - 0.02 * phase, 0.05]

    return change


def set_target(model, kind, rgba, size):
    geom = model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")]
    model.geom_type[geom] = kind
    model.geom_size[geom] = size
    model.geom_rgba[geom] = rgba
    return geom


T.SCENARIOS["stop_and_go"] = stop_and_go
BOX, ELLIPSOID = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
RED, YELLOW, BLUE, WHITE = [0.85, 0.2, 0.1, 1], [0.9, 0.75, 0.1, 1], [0.1, 0.3, 0.8, 1], [0.92, 0.92, 0.9, 1]

WORLDS = {
    "wood_circle": ("circle", WOOD, SPHERE, RED, [0.035, 0, 0], False),
    "wood_fast": ("fast", WOOD, BOX, YELLOW, [0.04, 0.04, 0.04], False),
    "plain_crossing": ("crossing", PLAIN, SPHERE, BLUE, [0.04, 0, 0], False),
    "carpet_rolling": ("rolling", CARPET, SPHERE, WHITE, [0.035, 0, 0], False),
    "tile_approach": ("approach", TILE, BOX, RED, [0.05, 0.03, 0.04], False),
    "tile_fast": ("fast", TILE, ELLIPSOID, BLUE, [0.05, 0.03, 0.03], False),
    "pulsing_light_circle": ("circle", None, SPHERE, RED, [0.035, 0, 0], True),
    "pulsing_light_wood": ("crossing", WOOD, BOX, YELLOW, [0.04, 0.04, 0.04], True),
    "walker_on_wood": ("circle", WOOD, BOX, BLUE, [0.05, 0.09, 0.05], "walk"),
    "walker_on_tile": ("crossing", TILE, BOX, RED, [0.05, 0.09, 0.05], "walk"),
    "stop_and_go": ("stop_and_go", None, SPHERE, RED, [0.035, 0, 0], False),
    "stop_and_go_wood": ("stop_and_go", WOOD, BOX, YELLOW, [0.04, 0.04, 0.04], False),
}



# NEW held-out worlds (2026-11-05, design 034 generality check; brought over from vision-sim-val on
# 2026-11-07 for 036): never run for tuning, never calibrated on
GREEN, BROWN = [0.2, 0.6, 0.25, 1], [0.4, 0.26, 0.15, 1]  # BROWN: close to the wood floor's own colours (camouflage)
CAPSULE, CYLINDER = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER
WORLDS.update({
    "rival_on_wood": ("two_objects", WOOD, SPHERE, RED, [0.035, 0, 0], False),     # a second moving object
    "camo_wood": ("circle", WOOD, BOX, BROWN, [0.04, 0.04, 0.04], False),
    "capsule_carpet": ("crossing", CARPET, CAPSULE, GREEN, [0.03, 0.04, 0], False),
    "cylinder_tile_pulsing": ("approach", TILE, CYLINDER, YELLOW, [0.04, 0.03, 0], True),
})

def run_world(name: str, seed: int, video: bool, scene: bool = False) -> dict:
    path, edit, kind, rgba, size, change = WORLDS[name]
    model = T.build_model(rgba, edit)
    geom = set_target(model, kind, rgba, size)
    on_frame = pulsing_light if change is True else walking_shape(geom) if change == "walk" else None
    result = T.run(path, 15, seed, video, model, v2=True, on_frame=on_frame, stem=f"{name}_s{seed}", scene=scene)
    return {"world": name, "seed": seed, **result}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="runs_heldout")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--scene", action="store_true")
    args = ap.parse_args()
    T.OUT = Path(args.out)
    results = []
    for name in WORLDS:
        for seed in range(args.seed, args.seed + args.seeds):
            results.append(run_world(name, seed, args.video, args.scene))
            print(json.dumps(results[-1]), flush=True)
    (T.OUT / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()


# NEW test worlds (2026-11-11, design 039 edge velocities; user: build test scenes, seeds >= 307): never tuned on.
def slide(t):
    """A long box resting on the floor, sliding along its own length (y) to and fro, about 0.3 m/s: its long
    edges say nothing about that motion by themselves; its ends and corners must."""
    y = 0.6 * (2 / np.pi) * np.arcsin(np.sin(0.75 * t))
    return np.array([1.0, y, 0.03])


def far_crossing(t):
    """A large box far away (3.5 m), resting on the floor, crossing sideways."""
    return np.array([3.5, 1.2 + 0.5 * np.sin(0.8 * t), 0.12])


def loom(t):
    """A box on the floor coming at the camera and going back, 2.0 m to 0.4 m, up to 0.4 m/s."""
    return np.array([1.2 + 0.8 * np.cos(0.5 * t), 0.1 * np.sin(0.5 * t), 0.05])


T.SCENARIOS.update({"slide": slide, "far_crossing": far_crossing, "loom": loom})
WORLDS.update({
    "slab_plain_slide": ("slide", PLAIN, BOX, RED, [0.03, 0.12, 0.03], False),
    "far_large_wood": ("far_crossing", WOOD, BOX, BLUE, [0.12, 0.12, 0.12], False),
    "loom_tile": ("loom", TILE, BOX, RED, [0.05, 0.05, 0.05], False),
})
