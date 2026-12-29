#!/usr/bin/env python3
"""Clips for the light-edge question: is an edge in the picture light (shade, highlight, shadow,
reflection) or a real boundary (the material changes, or the depth jumps)?

Training labels come later from the clips themselves (an edge that stays on the surface as the camera
moves is the surface's; one that slides over it, or changes with the light, is light's), with depth.
Each frame keeps the picture, depth and camera pose for that. The material-only picture (lights off,
every surface its own colour) is kept for EVALUATION ONLY: the real robot never has it.

The robot's trunk drifts as well as its head turns: under turning alone everything, a mirror image
included, maps the same whatever its depth, and nothing could be told apart.
Worlds are random (gen_concepts.build) and differ from the tuning and held-out worlds. Objects carry
patterns half the time (stripes, checks, dots, gradients: an object's own stripes are material, not
light), and some rooms have slats overhead that throw striped shadows (light's stripes).
For evaluation each frame is also rendered without shadows, without the mirror image, without
highlights, so every edge's source is known.

  python gen_light_edges.py --clips 20 --out data/light_edges/pilot --seed 41
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2

import mujoco
import numpy as np

import gen_concepts as GC
import gen_data as G
from track_sim import HEIGHT, PIXEL_NOISE, SERVO_HZ, WIDTH, Head

FPS = 15
FRAMES = 24


PATTERNS = 8
SLATS = 7


def pattern_image(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """A surface pattern: stripes (any width, either way), checks or dots, in two random colours."""
    a, b = (np.array(GC.random_colour(rng)) * 255).astype(np.uint8), (np.array(GC.random_colour(rng)) * 255).astype(np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    kind = rng.integers(3)
    period = int(rng.integers(6, 40))
    if kind == 0:
        on = ((yy if rng.random() < 0.5 else xx) // (period // 2)) % 2 == 0
    elif kind == 1:
        on = ((yy // period) + (xx // period)) % 2 == 0
    else:
        on = ((yy % period - period / 2) ** 2 + (xx % period - period / 2) ** 2) < (period * rng.uniform(0.15, 0.4)) ** 2
    return np.where(on[..., None], a, b)


def build(rng: np.random.Generator) -> mujoco.MjModel:
    """gen_concepts' room, plus patterned materials for objects and slats overhead."""
    spec = mujoco.MjSpec.from_file(str(GC.SCENE))
    texture = next(x for x in spec.textures if x.name == "groundplane")
    texture.builtin = rng.choice([mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mujoco.mjtBuiltin.mjBUILTIN_FLAT])
    texture.rgb1, texture.rgb2 = GC.random_colour(rng), GC.random_colour(rng)
    texture.mark = rng.choice([mujoco.mjtMark.mjMARK_NONE, mujoco.mjtMark.mjMARK_EDGE, mujoco.mjtMark.mjMARK_RANDOM])
    texture.markrgb = GC.random_colour(rng)
    texture.random = float(rng.uniform(0.0, 0.6))
    folder = Path(tempfile.mkdtemp(prefix="patterns_"))
    for k in range(PATTERNS):
        name = f"pattern{k}"
        if k < PATTERNS - 2:
            path = folder / f"{name}.png"
            cv2.imwrite(str(path), pattern_image(rng)[:, :, ::-1])
            spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_CUBE, file=str(path))
        else:  # MuJoCo's own: a gradient, and checks
            builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT if k == PATTERNS - 2 else mujoco.mjtBuiltin.mjBUILTIN_CHECKER
            spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_CUBE, builtin=builtin, width=64, height=64,
                             rgb1=GC.random_colour(rng), rgb2=GC.random_colour(rng))
        mat = spec.add_material(name=name, rgba=[1, 1, 1, 1], specular=float(rng.uniform(0, 0.8)), shininess=float(rng.uniform(0.1, 0.9)))
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    for i in range(G.MAX_TARGETS):
        body = spec.worldbody.add_body(name=f"target{i}", mocap=True, pos=[6, 0, 0.2])
        body.add_geom(name=f"target{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.04, 0.04, 0.04], contype=0, conaffinity=0)
    for i in range(G.CLUTTER):
        spec.worldbody.add_geom(name=f"clutter{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], pos=[6, 0, 0.1], contype=0, conaffinity=0)
    for i in range(SLATS):
        spec.worldbody.add_geom(name=f"slat{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 1.5, 0.01], pos=[20, 0, 1.0], contype=0, conaffinity=0, rgba=[0.6, 0.6, 0.6, 1])
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * WIDTH, 2 * HEIGHT
    return spec.compile()


def dress(m: mujoco.MjModel, rng: np.random.Generator, gid: dict) -> None:
    """Half the objects patterned; slats overhead in a third of the rooms."""
    patterns = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, f"pattern{k}") for k in range(PATTERNS)]
    for name, g in gid.items():
        if rng.random() < 0.5:
            m.geom_matid[g] = rng.choice(patterns)
            m.geom_rgba[g] = [1, 1, 1, 1]
        else:
            m.geom_matid[g] = -1
    over = rng.random() < 0.35
    gap, x0, height = rng.uniform(0.08, 0.25), rng.uniform(0.4, 1.2), rng.uniform(0.6, 1.4)
    for i in range(SLATS):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"slat{i}")
        m.geom_pos[g] = [x0 + i * gap, 0, height] if over else [20, 0, 1.0]


class Albedo:
    """The material-only picture: lights off, textured materials by their own colour (emission 1),
    material-less geoms filled with their rgba through the segmentation picture. Evaluation only."""

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.picture = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
        self.seg = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
        self.seg.enable_segmentation_rendering()

    def __call__(self, data: mujoco.MjData, cam: int) -> tuple[np.ndarray, np.ndarray]:
        m = self.m
        keep = (m.light_active.copy(), m.vis.headlight.active, m.mat_emission.copy(), m.mat_specular.copy(), m.mat_reflectance.copy())
        m.light_active[:] = 0
        m.vis.headlight.active = 0
        m.mat_emission[:] = 1.0
        m.mat_specular[:] = 0.0
        m.mat_reflectance[:] = 0.0
        self.picture.update_scene(data, camera=cam)
        self.picture.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.picture.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        out = self.picture.render().copy()
        m.light_active[:], m.vis.headlight.active, m.mat_emission[:], m.mat_specular[:], m.mat_reflectance[:] = keep
        self.seg.update_scene(data, camera=cam)
        s = self.seg.render()
        gid = s[..., 0]
        geom = (s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
        plain = geom & (m.geom_matid[np.clip(gid, 0, m.ngeom - 1)] < 0)
        out[plain] = (255 * m.geom_rgba[gid[plain], :3]).round().astype(np.uint8)
        return out, np.where(geom, gid, -1).astype(np.int16)


def variant(head, data, m, change: str) -> np.ndarray:
    """The same frame with one source of light's edges off (evaluation only)."""
    r = head.renderer
    keep = m.light_specular.copy()
    if change == "highlight":
        m.light_specular[:] = 0.0
    r.update_scene(data, camera=head.cam)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = change != "shadow"
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = change != "reflection"
    img = r.render().copy()
    m.light_specular[:] = keep
    return img


def clip(m, data, head, depth_r, albedo, rng, gid):
    movers = G.randomise(m, rng, gid)
    dress(m, rng, gid)
    m.light_diffuse[:] = rng.uniform(0.25, 1.0)
    data.qpos[:] = m.key("STAND").qpos
    mujoco.mj_forward(m, data)
    start = data.qpos[:3].copy()
    heading = rng.uniform(-0.6, 0.6)  # mostly forward, some sideways
    speed = rng.uniform(0.05, 0.3)  # m/s
    scan = rng.uniform(0.0, 0.5, 2) * [0.4, 1.0] * rng.choice([0, 1, 1])
    rate, phase = rng.uniform(0.3, 1.6, 2), rng.uniform(0, 6.3, 2)
    pulse = rng.choice([0.0, 0.0, 0.3]) * m.light_diffuse[0]
    pulse_rate, base_light = rng.uniform(0.5, 2.0), m.light_diffuse.copy()
    head.target = head.home.copy()
    out = {k: [] for k in ("rgb", "noisy", "no_shadow", "no_reflection", "no_highlight", "depth", "albedo", "seg", "cam_pos", "cam_mat", "light")}
    for k in range(FRAMES):
        t = k / FPS
        for i, mover in enumerate(movers):
            data.mocap_pos[i] = G.position(mover, t)
        m.light_diffuse[:] = base_light + pulse * np.sin(pulse_rate * t)
        mujoco.mj_forward(m, data)
        rgb = head.rgb().copy()
        out["rgb"].append(rgb)
        noisy = rgb.astype(np.float32) * rng.uniform(0.97, 1.03) + rng.normal(0, PIXEL_NOISE, rgb.shape)
        out["noisy"].append(np.clip(noisy, 0, 255).astype(np.uint8))
        for key, change in (("no_shadow", "shadow"), ("no_reflection", "reflection"), ("no_highlight", "highlight")):
            out[key].append(variant(head, data, m, change))
        depth_r.update_scene(data, camera=head.cam)
        out["depth"].append(depth_r.render().astype(np.float32))
        a, s = albedo(data, head.cam)
        out["albedo"].append(a)
        out["seg"].append(s)
        out["cam_pos"].append(data.cam_xpos[head.cam].copy())
        out["cam_mat"].append(data.cam_xmat[head.cam].reshape(3, 3).copy())
        out["light"].append(m.light_diffuse.copy())
        head.target = head.home + scan * np.sin(rate * t + phase)
        for j in range(SERVO_HZ // FPS):
            tt = t + (j + 1) / SERVO_HZ
            data.qpos[0:2] = start[:2] + speed * tt * np.array([np.cos(heading), np.sin(heading)])
            head.servo_tick()
            mujoco.mj_kinematics(m, data)
    return {k: np.stack(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--out", default="data/light_edges/pilot")
    ap.add_argument("--seed", type=int, default=41)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tools = None
    for c in range(args.clips):
        if c % GC.CLIPS_PER_WORLD == 0:
            if tools:
                for r in tools:
                    r.close()
            m = build(rng)
            data = mujoco.MjData(m)
            data.qpos[:] = m.key("STAND").qpos
            mujoco.mj_forward(m, data)
            head = Head(m, data)
            depth_r = mujoco.Renderer(m, height=HEIGHT, width=WIDTH)
            depth_r.enable_depth_rendering()
            albedo = Albedo(m)
            names = [*(f"target{i}" for i in range(G.MAX_TARGETS)), *(f"clutter{i}" for i in range(G.CLUTTER))]
            gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names}
            tools = (head.renderer, depth_r, albedo.picture, albedo.seg)
        arrays = clip(m, data, head, depth_r, albedo, rng, gid)
        movers = np.array([gid[f"target{i}"] for i in range(G.MAX_TARGETS)])
        np.savez_compressed(
            out / f"clip_{c:04d}.npz", K=head.K, movers=movers, depth=arrays.pop("depth").astype(np.float16), **arrays
        )
        print(c + 1, flush=True)


if __name__ == "__main__":
    main()
