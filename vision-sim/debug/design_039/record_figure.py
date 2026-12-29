"""A test world for parts that move apart (user, 2026-11-13: every edge may move on its own, as a person in one
colour moves hands and feet apart from the body): a figure in one colour walks to and fro across the view, its
legs and arms swinging (seen from the side). Each part is its own geom, so seg_id gives each part's own truth;
target_alone is the whole figure. Recorded as design_029's recorder does (the same frames and truth renders).

  python debug/design_039/record_figure.py SEED [world]     -> data/figure039/<world>_s<SEED>.npz
"""

import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "debug" / "design_029"))
import heldout as H  # noqa: E402
import track_sim as T  # noqa: E402
import record_runs as RR  # noqa: E402

OUT = Path(os.environ["REC_OUT"]) if os.environ.get("REC_OUT") else ROOT / "data" / "figure039"
BLUE = [0.1, 0.3, 0.8, 1]
HIP_Z, TORSO = 0.085, [0.025, 0.035, 0.045]  # torso half sizes (depth, along the walk, up)
LEG, ARM, R_LIMB = 0.075, 0.06, 0.011  # limb lengths (pivot to tip), capsule radius
HEAD_R = 0.025
STEP_HZ, LEG_AMP, ARM_AMP = 1.2, 0.6, 0.8  # stride rate, swing amplitudes (rad)


def walk(t):
    """Across the view and back (as track_sim.crossing), the torso's middle above the hips."""
    y = 0.6 * (2 / np.pi) * np.arcsin(np.sin(0.6 * t + 1.2))
    return np.array([1.1, y, HIP_Z + TORSO[2]])


# limbs: (name, pivot offset from the torso middle, length, swing sign, amplitude)
LIMBS = [("leg_near", [-0.012, 0, -TORSO[2]], LEG, +1, LEG_AMP), ("leg_far", [0.012, 0, -TORSO[2]], LEG, -1, LEG_AMP),
         ("arm_near", [-TORSO[0] - R_LIMB, 0, TORSO[2] - 0.01], ARM, -1, ARM_AMP),
         ("arm_far", [TORSO[0] + R_LIMB, 0, TORSO[2] - 0.01], ARM, +1, ARM_AMP)]


def make_edit(floor_edit, rgba):
    def edit(spec):
        if floor_edit is not None:
            floor_edit(spec)
        for name, *_ in LIMBS:
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[R_LIMB, 0.01, 0], rgba=rgba,
                                    pos=[5, 0, -1], contype=0, conaffinity=0)
        spec.worldbody.add_geom(name="head", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[HEAD_R, 0, 0], rgba=rgba,
                                pos=[5, 0, -1], contype=0, conaffinity=0)
    return edit


def pose(model, t):
    """Place the limbs and head about the torso at time t; the walking direction sets which way is forward."""
    p = walk(t)
    fwd = np.sign(walk(t + 0.01)[1] - p[1]) or 1.0
    ph = np.sin(2 * np.pi * STEP_HZ * t)
    for name, off, L, sgn, amp in LIMBS:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        th = fwd * sgn * amp * ph  # about the x axis (depth): a swing in the image plane
        d = np.array([0.0, np.sin(th), -np.cos(th)])  # pivot -> tip, swung forward along +y for th > 0
        piv = p + np.array(off)
        model.geom_size[g] = [R_LIMB, (L - R_LIMB) / 2, 0]
        model.geom_pos[g] = piv + d * (L - R_LIMB) / 2
        # the capsule lies along its local z; turning by th about x takes z to (0, -sin th, cos th) = -d (a capsule
        # is the same end to end, so only the line matters)
        model.geom_quat[g] = [np.cos(th / 2), np.sin(th / 2), 0, 0]
    gh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head")
    model.geom_pos[gh] = p + np.array([0, 0, TORSO[2] + HEAD_R + 0.004])


def figure_geoms(model, torso):
    return [torso] + [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n, *_ in LIMBS] + \
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "head")]


class FigureRecorder(RR.Recorder):
    """As design_029's recorder, with the whole figure (all its geoms) as the target in target_alone and no_target."""

    def __init__(self, model, geoms):
        super().__init__(model, geoms[0], False)
        self.tgs = geoms

    def __call__(self, frame, model, data, head, noisy, rgb, rel, tracker_mask, row):
        keep = model.geom_group[self.tgs].copy()
        tg = self.tg
        # the parent moves only the torso into group 5 (for target_alone and no_target) and back: before each of
        # its renders, the figure's other geoms follow the torso's group
        render_seg, render_sharp = self.seg.update_scene, self.sharp.update_scene

        def seg_update(d, camera=None, scene_option=None):
            model.geom_group[self.tgs[1:]] = 5 if model.geom_group[tg] == 5 else keep[1:]
            return render_seg(d, camera=camera, scene_option=scene_option) if scene_option is not None else render_seg(d, camera=camera)

        def sharp_update(d, camera=None, scene_option=None):
            model.geom_group[self.tgs[1:]] = 5 if model.geom_group[tg] == 5 else keep[1:]
            return render_sharp(d, camera=camera, scene_option=scene_option) if scene_option is not None else render_sharp(d, camera=camera)

        self.seg.update_scene, self.sharp.update_scene = seg_update, sharp_update
        try:
            super().__call__(frame, model, data, head, noisy, rgb, rel, tracker_mask, row)
        finally:
            self.seg.update_scene, self.sharp.update_scene = render_seg, render_sharp
            model.geom_group[self.tgs] = keep
        # target_alone: any of the figure's geoms (the parent compared with the torso's id only)
        self.f["target_alone"][-1] = self._alone(model, data, head)

    def _alone(self, model, data, head):
        keep = model.geom_group[self.tgs].copy()
        model.geom_group[self.tgs] = 5
        RR.mujoco.Renderer.update_scene(self.seg, data, camera=head.cam, scene_option=self.alone)
        a = self.seg.render()
        model.geom_group[self.tgs] = keep
        return np.isin(a[..., 0], self.tgs) & (a[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)


WORLDS = {"figure_plain": (H.PLAIN, BLUE), "figure_tile": (H.TILE, BLUE)}


def forward_with_turns(geoms):
    """mj_forward, then the limbs' and head's orientation written from geom_quat (2026-11-14: geoms on the world
    body keep their compiled orientation; mj_forward moved them but never turned them, the limbs stayed upright)."""
    orig = mujoco.mj_forward

    def fwd(model, data):
        orig(model, data)
        for g in geoms[1:]:
            mujoco.mju_quat2Mat(data.geom_xmat[g], model.geom_quat[g])
            data.geom_xpos[g] = model.geom_pos[g]
    return orig, fwd


def record(world, seed):
    floor_edit, rgba = WORLDS[world]
    T.SCENARIOS["figure_walk"] = walk
    model = T.build_model(rgba, make_edit(floor_edit, rgba))
    torso = H.set_target(model, mujoco.mjtGeom.mjGEOM_BOX, rgba, TORSO)
    geoms = figure_geoms(model, torso)
    rec = FigureRecorder(model, geoms)
    work = OUT / "_run"
    work.mkdir(parents=True, exist_ok=True)
    T.OUT = work
    orig, fwd = forward_with_turns(geoms)
    mujoco.mj_forward = fwd
    try:
        result = T.run("figure_walk", 15, seed, False, model, v2=True, on_frame=pose, stem=f"{world}_s{seed}", recorder=rec)
    finally:
        mujoco.mj_forward = orig
    arrays = {k: np.stack(v) for k, v in rec.f.items() if v}
    names = ["torso"] + [n for n, *_ in LIMBS] + ["head"]
    np.savez_compressed(OUT / f"{world}_s{seed}.npz", K=rec.K, target_geom=torso, figure_geoms=np.array(geoms),
                        figure_names=np.array(names), **arrays)
    (OUT / f"{world}_s{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rec.rows))
    return result


if __name__ == "__main__":
    seed = int(sys.argv[1])
    world = sys.argv[2] if len(sys.argv) > 2 else "figure_plain"
    OUT.mkdir(parents=True, exist_ok=True)
    r = record(world, seed)
    print(json.dumps({"world": world, "seed": seed, **{k: r.get(k) for k in ("locked_pct", "well_outlined_pct")}}))
