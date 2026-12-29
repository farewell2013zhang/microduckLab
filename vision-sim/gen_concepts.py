#!/usr/bin/env python3
"""Clips labelled by concept, not by task: what kind of thing is each pixel?

0 background, 1 moving object, 2 floor, 3 shadow, 4 reflection, 5 still object, 6 the robot itself.
The renderer can switch shadows and
reflections off, so what each one adds to the picture is known exactly, for free, in any world.
Floors here are random and must stay different from the worlds in heldout.py.

  python gen_concepts.py --clips 3000 --out data/concepts/train --seed 21
"""

from __future__ import annotations

import argparse
import colorsys
from pathlib import Path

import cv2
import mujoco
import numpy as np

import gen_data as G
from track_sim import GYRO_NOISE, HEIGHT, JOINT_POSITION_NOISE, PIXEL_NOISE, SERVO_HZ, WIDTH, Head, SCENE, rotvec_matrix

BACKGROUND, OBJECT, FLOOR, SHADOW, REFLECTION, STILL_OBJECT, ROBOT = range(7)
FPS = 15
FRAMES = 24
SAMPLE_EVERY = 2
INPUT_FRAMES = 4
CLIPS_PER_WORLD = 4
SHADE_LEVEL = 6.0


def random_colour(rng: np.random.Generator) -> list[float]:
    return list(colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.7), rng.uniform(0.1, 0.9)))


def build(rng: np.random.Generator) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE))
    texture = next(x for x in spec.textures if x.name == "groundplane")
    texture.builtin = rng.choice([mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mujoco.mjtBuiltin.mjBUILTIN_FLAT])
    texture.rgb1, texture.rgb2 = random_colour(rng), random_colour(rng)
    texture.mark = rng.choice([mujoco.mjtMark.mjMARK_NONE, mujoco.mjtMark.mjMARK_EDGE, mujoco.mjtMark.mjMARK_RANDOM])
    texture.markrgb = random_colour(rng)
    texture.random = float(rng.uniform(0.0, 0.6))
    for i in range(G.MAX_TARGETS):
        body = spec.worldbody.add_body(name=f"target{i}", mocap=True, pos=[6, 0, 0.2])
        body.add_geom(name=f"target{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.04, 0.04, 0.04], contype=0, conaffinity=0)
    for i in range(G.CLUTTER):
        spec.worldbody.add_geom(name=f"clutter{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], pos=[6, 0, 0.1], contype=0, conaffinity=0)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * WIDTH, 2 * HEIGHT  # upright 640-tall frames
    return spec.compile()


def render_with(renderer: mujoco.Renderer, data: mujoco.MjData, camera: int, shadows: bool, reflections: bool) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = reflections
    return renderer.render().astype(np.float32)


def labels(
    segment: np.ndarray, plain: np.ndarray, with_shadow: np.ndarray, full: np.ndarray, moving: np.ndarray, floor_id: int, still_ids: list[int]
) -> np.ndarray:
    geoms = (segment[..., 0]) * (segment[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) - 1 * (segment[..., 1] != mujoco.mjtObj.mjOBJ_GEOM)
    out = np.full(geoms.shape, BACKGROUND, np.uint8)
    out[geoms >= 0] = ROBOT  # every geom that is not named below belongs to the duck
    out[np.isin(geoms, still_ids)] = STILL_OBJECT
    on_floor = geoms == floor_id
    out[on_floor] = FLOOR
    shade = (plain - with_shadow).max(axis=2) > SHADE_LEVEL  # only darkening: the switch also brightens the floor
    mirrored = np.abs(full - with_shadow).max(axis=2) > SHADE_LEVEL
    out[on_floor & mirrored] = REFLECTION
    out[on_floor & shade] = SHADOW  # where both fall, the darkening is what the eye goes by
    out[moving] = OBJECT
    return out


def walker_change(model: mujoco.MjModel, geom: int, t: float, rate: float) -> None:
    phase = np.sin(rate * t)
    base = model.geom_size[geom].copy()
    model.geom_size[geom] = [base[0] * (1 + 0.04 * phase), base[1] * (1 - 0.04 * phase), base[2]]


def clip(m, data, head, seg, picture, rng, gid, floor_id, S):
    still_ids = list(gid.values())  # anything of these that is moving is overwritten as OBJECT
    movers = G.randomise(m, rng, gid)
    m.light_diffuse[:] = rng.uniform(0.25, 1.0)
    data.qpos[:] = m.key("STAND").qpos
    mujoco.mj_forward(m, data)
    scan = rng.uniform(0.0, 0.5, 2) * [0.4, 1.0] * rng.choice([0, 1, 1])
    rate, phase = rng.uniform(0.3, 1.6, 2), rng.uniform(0, 6.3, 2)
    pulse = rng.choice([0.0, 0.0, 0.2]) * m.light_diffuse[0]
    pulse_rate, base_light = rng.uniform(0.5, 2.0), m.light_diffuse.copy()
    change = rng.uniform(2.0, 6.0) if rng.random() < 0.3 else 0.0
    frames, relatives, truth = [], [], {}
    R_prev = None
    for k in range(FRAMES):
        t = k / FPS
        for i, mover in enumerate(movers):
            data.mocap_pos[i] = G.position(mover, t)
            if change and mover is not None:
                walker_change(m, gid[f"target{i}"], t, change)
        m.light_diffuse[:] = base_light + pulse * np.sin(pulse_rate * t)
        mujoco.mj_forward(m, data)
        rgb = head.rgb().astype(np.float32)
        noisy = np.clip(rgb * rng.uniform(0.97, 1.03) + rng.normal(0, PIXEL_NOISE, rgb.shape), 0, 255).astype(np.uint8)
        R_now = head.R()
        rel = np.eye(3) if R_prev is None else rotvec_matrix(rng.normal(0, GYRO_NOISE / np.sqrt(FPS), 3)) @ (S @ R_now.T @ R_prev @ S)
        R_prev = R_now
        frames.append(noisy)
        relatives.append(rel)
        if k >= INPUT_FRAMES and (k - INPUT_FRAMES) % SAMPLE_EVERY == 0:
            seg.update_scene(data, camera=head.cam)
            segment = seg.render()
            moving = np.zeros(segment.shape[:2], bool)
            for i, mover in enumerate(movers):
                if mover is not None:
                    moving |= (segment[..., 0] == gid[f"target{i}"]) & (segment[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            plain = render_with(picture, data, head.cam, False, False)
            shadowed = render_with(picture, data, head.cam, True, False)
            full = render_with(picture, data, head.cam, True, True)
            truth[k] = labels(segment, plain, shadowed, full, moving, floor_id, still_ids)
        head.target = head.home + scan * np.sin(rate * t + phase)
        for _ in range(SERVO_HZ // FPS):
            head.servo_tick()
            mujoco.mj_kinematics(m, data)
    return frames, relatives, truth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--out", default="data/concepts/preview")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--shard-clips", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    S = np.diag([1.0, -1.0, -1.0])
    xs, ys = [], []
    tools = None
    for c in range(args.clips):
        if c % CLIPS_PER_WORLD == 0:
            if tools:
                tools[2].renderer.close(), tools[3].close(), tools[4].close()
            m = build(rng)
            data = mujoco.MjData(m)
            data.qpos[:] = m.key("STAND").qpos
            mujoco.mj_forward(m, data)
            head = Head(m, data)
            seg = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
            seg.enable_segmentation_rendering()
            picture = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
            names = [*(f"target{i}" for i in range(G.MAX_TARGETS)), *(f"clutter{i}" for i in range(G.CLUTTER))]
            gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names}
            floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            tools = (m, data, head, seg, picture)
        frames, relatives, truth = clip(m, data, head, seg, picture, rng, gid, floor_id, S)
        for end, label in truth.items():
            xs.append(G.stack(frames, relatives, end, head.K))
            ys.append(cv2.resize(label, (G.OUT_W, G.OUT_H), interpolation=cv2.INTER_NEAREST))
        if (c + 1) % 10 == 0:
            print(c + 1, flush=True)
        if (c + 1) % args.shard_clips == 0 or c + 1 == args.clips:
            path = out.parent / f"{out.name}_{c // args.shard_clips:03d}.npz"
            np.savez_compressed(path, x=np.stack(xs), y=np.stack(ys))
            print(path, len(xs), np.bincount(np.concatenate([y.ravel() for y in ys]), minlength=7), flush=True)
            xs, ys = [], []


if __name__ == "__main__":
    main()
