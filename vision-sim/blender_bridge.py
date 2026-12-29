"""Blender (EEVEE) as the robot's eye (2026-11-16, user: test on a more realistic renderer). MuJoCo keeps the physics,
the head, the sensors and the truth renders (segmentation: geometry only, the same in both); only the camera picture
comes from Blender (debug/design_040/blender_server.py, in its own venv).

Exported: the world's geoms and the mocap bodies' (target, rival) with their materials (procedural textures by
file, MuJoCo's texrepeat per metre), the lights, the headlight; each frame the camera pose, the moving geoms, the
lights' current strength. Exposure: set once on the first frame so that the picture's mean brightness is MuJoCo's
(a camera with a fixed exposure)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
PY = Path.home() / "MicroduckLab/.venvs/blender/bin/python"
SERVER = ROOT / "debug/design_040/blender_server.py"
TEX = ROOT / "data/textures_proc"
TYPES = {int(mujoco.mjtGeom.mjGEOM_PLANE): "plane", int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
         int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule"}


def _name(model, obj, i):
    return mujoco.mj_id2name(model, obj, i) or ""


class BlenderEye:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cam_id: int, width: int, height: int, floor_file: str | None, samples: int = 16):
        self.m, self.cam, self.w, self.h = model, cam_id, width, height
        self.out = os.path.join(tempfile.mkdtemp(prefix="beye_"), "frame.png")
        mujoco.mj_forward(model, data)
        self.moving = [g for g in range(model.ngeom) if model.body_mocapid[model.geom_bodyid[g]] >= 0 and int(model.geom_type[g]) in TYPES]
        geoms = []
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            if not (b == 0 or model.body_mocapid[b] >= 0) or model.geom_type[g] not in TYPES or model.geom_group[g] > 2:
                continue
            if model.geom_rgba[g][3] == 0:
                continue
            geoms.append(dict(id=int(g), type=TYPES[int(model.geom_type[g])], size=model.geom_size[g].tolist(), pos=data.geom_xpos[g].tolist(),
                              mat=data.geom_xmat[g].tolist(), material=self._material(g, floor_file)))
        lights = []
        centre = np.array([1.2, 0.0, 0.1])  # where the targets go: the reference distance for point and spot lights
        for i in range(model.nlight):
            pos = data.light_xpos[i].copy()
            lights.append(dict(pos=pos.tolist(), dir=data.light_xdir[i].tolist(), diffuse=model.light_diffuse[i].tolist(),
                               directional=bool(int(model.light_type[i]) == int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)),
                               spot=bool(int(model.light_type[i]) == int(mujoco.mjtLightType.mjLIGHT_SPOT)),
                               cutoff=float(model.light_cutoff[i]), exponent=float(model.light_exponent[i]),
                               castshadow=bool(model.light_castshadow[i]), softness=float(getattr(model, "light_bulbradius", np.zeros(model.nlight))[i]),
                               ref_dist=float(np.linalg.norm(pos - centre))))
        self.light_base = model.light_diffuse.copy()
        amb = np.clip(model.vis.headlight.ambient + model.light_ambient.sum(0), 0, 1)
        fovy = float(model.cam_fovy[cam_id])
        scene = dict(geoms=geoms, lights=lights, ambient=amb.tolist(), head_ref_dist=1.2, samples=samples,
                     camera=dict(width=width, height=height, fovy=fovy), out=self.out)
        self.p = subprocess.Popen([str(PY), str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.environ.get("BEYE_LOG", os.devnull), "w"), text=True, bufsize=1)
        self.p.stdin.write(json.dumps(scene) + "\n")
        self.p.stdin.flush()
        self._wait("ready")
        self.exposure = None

    def _material(self, g, floor_file):
        m = self.m
        mid = m.geom_matid[g]
        if mid < 0:
            return dict(rgba=m.geom_rgba[g].tolist())
        name = _name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mid)
        spec = dict(rgba=m.mat_rgba[mid].tolist(), reflectance=float(m.mat_reflectance[mid]), repeat=m.mat_texrepeat[mid].tolist())
        tid = m.mat_texid[mid][int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]
        if tid >= 0:
            tname = _name(m, mujoco.mjtObj.mjOBJ_TEXTURE, tid)
            if tname == "groundplane":
                f = floor_file
            else:
                stem = tname.replace("tex_t_", "").replace("tex_", "")
                f = str(TEX / f"{stem}.png")
            if f and os.path.exists(f):
                spec["file"] = f
        if name == "groundplane" and "file" not in spec:
            spec = dict(rgba=[0.5, 0.5, 0.55, 1])
        return spec

    def _wait(self, word):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("blender server ended")
            if line.strip() == word:
                return

    def render(self, data: mujoco.MjData, mujoco_frame=None) -> np.ndarray:
        """This frame's picture (H x W x 3 RGB uint8). mujoco_frame: MuJoCo's own picture of the first frame, for
        the exposure."""
        M = np.eye(4)
        M[:3, :3] = data.cam_xmat[self.cam].reshape(3, 3)
        M[:3, 3] = data.cam_xpos[self.cam]
        geoms = {int(g): [data.geom_xpos[g].tolist(), data.geom_xmat[g].tolist(), self.m.geom_size[g].tolist()] for g in self.moving}
        scale = [float(np.max(self.m.light_diffuse[i]) / max(np.max(self.light_base[i]), 1e-9)) for i in range(self.m.nlight)]
        msg = dict(cam=M.ravel().tolist(), geoms=geoms, lights=scale, head=self.m.vis.headlight.diffuse.tolist(), exposure=self.exposure or 0.0, debug=os.environ.get("BEYE_DEBUG"))
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        self._wait("done")
        img = cv2.cvtColor(cv2.imread(self.out), cv2.COLOR_BGR2RGB)
        if self.exposure is None and mujoco_frame is not None:
            # exposure in stops so that the mean brightness (linear) matches MuJoCo's picture
            lin = lambda a: (np.asarray(a, np.float32) / 255.0) ** 2.2
            ratio = float(lin(mujoco_frame).mean() / max(lin(img).mean(), 1e-6))
            self.exposure = float(np.log2(max(ratio, 1e-3)))
            return self.render(data)
        return img

    def close(self):
        try:
            self.p.stdin.write(json.dumps(dict(quit=True)) + "\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()
