#!/usr/bin/env python3
"""Clips for the motion model: rotation-aligned frames in, "what really moves" mask out.

Labels come from MuJoCo's segmentation render, which draws bodies and nothing else: a reflection
or a shadow is simply not in it, so both are background without anyone labelling them. A clip may
hold nothing that moves, and then the right answer is an empty mask.

  python gen_data.py --clips 300 --out data/train --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from track_sim import GYRO_NOISE, HEIGHT, PIXEL_NOISE, SCENE, SERVO_HZ, WIDTH, Head, rotvec_matrix
from tracker import homography

FPS = 15
CLIP_FRAMES = 36
INPUT_FRAMES = 4
SAMPLE_EVERY = 3
OUT_W, OUT_H = 90, 160  # upright: 360 wide x 640 tall, quartered
MAX_TARGETS = 2
CLUTTER = 8
GEOM_TYPES = [mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CAPSULE]


def build() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for i in range(MAX_TARGETS):
        body = spec.worldbody.add_body(name=f"target{i}", mocap=True, pos=[5, 0, 0.2])
        body.add_geom(name=f"target{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.04, 0.04, 0.04], contype=0, conaffinity=0)
    for i in range(CLUTTER):
        spec.worldbody.add_geom(
            name=f"clutter{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], pos=[5, 0, 0.1], contype=0, conaffinity=0
        )
    return spec.compile()


def randomise(m: mujoco.MjModel, rng: np.random.Generator, gid: dict) -> list[dict]:
    """A new room: clutter, floor shine, light; then the movers."""
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")
    m.mat_reflectance[floor] = rng.choice([0.0, 0.1, 0.2, 0.4])
    m.light_diffuse[:] = rng.uniform(0.3, 0.9)
    for i in range(CLUTTER):
        g = gid[f"clutter{i}"]
        m.geom_pos[g] = [rng.uniform(0.6, 3.5), rng.uniform(-1.8, 1.8), 0.0]
        m.geom_size[g] = rng.uniform(0.04, 0.3, 3)
        m.geom_pos[g][2] = m.geom_size[g][2]
        m.geom_rgba[g] = [*rng.uniform(0.1, 0.95, 3), 1]
        m.geom_quat[g] = [np.cos(a := rng.uniform(0, 1.5)), 0, 0, np.sin(a)]
    movers = []
    count = rng.choice([0, 1, 1, 1, 2])
    for i in range(MAX_TARGETS):
        g = gid[f"target{i}"]
        kind = rng.integers(len(GEOM_TYPES))
        m.geom_type[g] = GEOM_TYPES[kind]
        size = rng.uniform(0.02, 0.09)
        m.geom_size[g] = [size, size * rng.uniform(0.6, 1.4), size * rng.uniform(0.6, 1.4)]
        low_contrast = rng.random() < 0.25
        rgb = rng.uniform(0.1, 0.45, 3) * [0.7, 0.9, 1.2] if low_contrast else rng.uniform(0.05, 1.0, 3)
        m.geom_rgba[g] = [*np.clip(rgb, 0, 1), 1]
        if i >= count:
            movers.append(None)
            continue
        centre = np.array([rng.uniform(0.6, 2.2), rng.uniform(-0.8, 0.8), 0.0])
        centre[2] = rng.choice([size, rng.uniform(size, 0.45)])  # on the floor or in the air
        movers.append(
            {
                "centre": centre,
                "amp": rng.uniform(0.03, 0.6, 3) * [1, 1, 0.3 if centre[2] > size else 0],
                "freq": rng.uniform(0.3, 2.2, 3),
                "phase": rng.uniform(0, 6.3, 3),
            }
        )
    return movers


def position(mover: dict | None, t: float) -> np.ndarray:
    if mover is None:
        return np.array([rng_far, 0.0, 0.2])
    p = mover["centre"] + mover["amp"] * np.sin(mover["freq"] * t + mover["phase"])
    p[2] = max(p[2], 0.02)
    return p


rng_far = 6.0  # a mover not in use waits behind everything


def clip(m, renderer_seg, head, data, rng, gid, S):
    movers = randomise(m, rng, gid)
    data.qpos[:] = m.key("STAND").qpos
    mujoco.mj_forward(m, data)
    scan = rng.uniform(0.0, 0.5, 2) * [0.4, 1.0] * rng.choice([0, 1, 1])
    rate = rng.uniform(0.3, 1.6, 2)
    phase = rng.uniform(0, 6.3, 2)
    target_ids = {gid[f"target{i}"] for i in range(MAX_TARGETS)}
    frames, relatives, labels = [], [], []
    R_prev = None
    for k in range(CLIP_FRAMES):
        t = k / FPS
        for i, mover in enumerate(movers):
            data.mocap_pos[i] = position(mover, t)
        mujoco.mj_forward(m, data)
        rgb = head.rgb().astype(np.float32)
        rgb = np.clip(rgb * rng.uniform(0.97, 1.03) + rng.normal(0, PIXEL_NOISE, rgb.shape), 0, 255).astype(np.uint8)
        renderer_seg.update_scene(data, camera=head.cam)
        seg = renderer_seg.render()
        mask = np.isin(seg[..., 0], list(target_ids)) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        moving = np.zeros_like(mask)
        for i, mover in enumerate(movers):
            if mover is not None:
                moving |= (seg[..., 0] == gid[f"target{i}"]) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        R_now = head.R()
        if R_prev is None:
            rel = np.eye(3)
        else:
            rel = rotvec_matrix(rng.normal(0, GYRO_NOISE / np.sqrt(FPS), 3)) @ (S @ R_now.T @ R_prev @ S)
        R_prev = R_now
        frames.append(rgb)
        relatives.append(rel)
        labels.append(moving)
        head.target = head.home + scan * np.sin(rate * t + phase)
        for _ in range(SERVO_HZ // FPS):
            head.servo_tick()
            mujoco.mj_kinematics(m, data)
    return frames, relatives, labels


def stack(frames, relatives, end, K) -> np.ndarray:
    """INPUT_FRAMES grey frames, oldest first, each turned into the newest frame's view."""
    H = np.eye(3)
    aligned = [cv2.resize(cv2.cvtColor(frames[end], cv2.COLOR_RGB2GRAY), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)]
    for back in range(1, INPUT_FRAMES):
        H = H @ homography(K, relatives[end - back + 1])
        warped = cv2.warpPerspective(cv2.cvtColor(frames[end - back], cv2.COLOR_RGB2GRAY), H, (WIDTH, HEIGHT))
        aligned.insert(0, cv2.resize(warped, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA))
    colour = cv2.resize(frames[end], (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    return np.dstack([*aligned, colour])  # H W (frames + 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--out", default="data/preview")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard-clips", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    m = build()
    data = mujoco.MjData(m)
    data.qpos[:] = m.key("STAND").qpos
    mujoco.mj_forward(m, data)
    head = Head(m, data)
    seg = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
    seg.enable_segmentation_rendering()
    gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in [*(f"target{i}" for i in range(MAX_TARGETS)), *(f"clutter{i}" for i in range(CLUTTER))]}
    S = np.diag([1.0, -1.0, -1.0])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    xs, ys = [], []
    for c in range(args.clips):
        frames, relatives, labels = clip(m, seg, head, data, rng, gid, S)
        for end in range(INPUT_FRAMES, CLIP_FRAMES, SAMPLE_EVERY):
            xs.append(stack(frames, relatives, end, head.K))
            ys.append(cv2.resize(labels[end].astype(np.uint8), (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST))
        if (c + 1) % 10 == 0:
            print(c + 1, flush=True)
        if (c + 1) % args.shard_clips == 0 or c + 1 == args.clips:
            # A shard at a time: the whole set would not fit in 8 GB, and a crash keeps what is done.
            path = out.parent / f"{out.name}_{c // args.shard_clips:03d}.npz"
            np.savez_compressed(path, x=np.stack(xs), y=np.stack(ys))
            print(path, len(xs), "positive", sum(y.any() for y in ys), flush=True)
            xs, ys = [], []


if __name__ == "__main__":
    main()
