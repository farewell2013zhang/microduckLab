"""Training scenes for the on-board network (design 042; user 2026-11-17: labels from the TRUTH in simulation).

Every seed (>= 1000; the 40 evaluation runs are never used here) makes its own room: floor texture and colour, walls,
3-10 still things (some of the target's colour), lights; one moving target of a random shape / look / path / speed
(some deforming like a walker), in 40 % of scenes a second moving thing; the robot itself stands, walks forward /
back and turns with a gait's bob and sway; its head follows the target (with a tracker's error and lag) or looks
around. Per frame (15 fps, 12 s): the clean picture and the labels at half size (180 x 320), the sensors' camera step.

Labels per pixel (uint8): class in the low 3 bits - 0 sky / nothing, 1 moving solid (the target or the other mover),
2 floor, 3 still thing (furniture, walls), 4 the robot itself; bit 3 (8) moving light: the movers' shadows and
reflections - pixels (not the movers' own) that change by more than Z(alpha) sqrt(2) pixel-noise units when the movers
are taken away.

Sensors: rotation from sensor_model.RobotSensors (head encoders + trunk gyro, its declared errors); translation, floor
normal and height from the truth with errors (the walking trunk's odometry: 10 % of the step + 1 mm, floor tilt 0.5
deg, height 3 mm - all GUESS, to measure on the robot).

Usage: python datagen.py OUT_DIR SEED [SEED ...]     (writes OUT_DIR/s<seed>.npz and a preview png)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

import motion_evidence as ME
import realistic_worlds as RW
import track_sim as T
from sensor_model import RobotSensors, declared_cov

FPS = 15.0
HALF = (T.WIDTH // 2, T.HEIGHT // 2)  # cv2 size (w, h) = (180, 320)
S = np.diag([1.0, -1.0, -1.0])
GEOM = mujoco.mjtGeom
KINDS = [GEOM.mjGEOM_SPHERE, GEOM.mjGEOM_BOX, GEOM.mjGEOM_ELLIPSOID, GEOM.mjGEOM_CAPSULE, GEOM.mjGEOM_CYLINDER]
LIGHT_DIFF = ME.Z(ME.ALPHA) * np.sqrt(2.0) * T.PIXEL_NOISE  # a visible change, at alpha, for two noisy pictures
ODO_SCALE_SD, ODO_SD, TILT_SD, HEIGHT_SD = 0.10, 0.001, np.radians(0.5), 0.003  # GUESS


# ------------------------------------------------------------------ random looks
def _rand_rgb(rng, sat=(0.2, 0.9), val=(0.2, 0.95)):
    h, s, v = rng.random(), rng.uniform(*sat), rng.uniform(*val)
    c = cv2.cvtColor(np.uint8([[[h * 179, s * 255, v * 255]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255.0
    return [float(c[0]), float(c[1]), float(c[2])]


def _wood_base(rng):
    """A wood's brown: green and blue as fractions of red (pale birch to dark walnut)."""
    r = rng.uniform(80, 210)
    return (int(r), int(r * rng.uniform(0.55, 0.75)), int(r * rng.uniform(0.3, 0.5)))


def _textures(rng, folder: Path):
    """This scene's own textures (the room code's makers with random colours)."""
    folder.mkdir(parents=True, exist_ok=True)
    c255 = lambda: tuple(int(255 * x) for x in _rand_rgb(rng))
    made = {
        "wood": RW.wood_planks(rng, base=_wood_base(rng)),
        "carpet": RW.carpet(rng, base=c255(), border=None if rng.random() < 0.6 else c255()),
        "tiles": RW.tiles(rng, n=int(rng.integers(3, 7)), base=c255(), grout=c255()),
        "plain": np.clip(np.array(c255(), np.float32)[None, None] + rng.normal(0, 4, (256, 256, 3)), 0, 255),
        "plaster": RW.plaster(rng, base=tuple(int(x) for x in rng.uniform(170, 240, 3))),
        "cardboard": RW.cardboard(rng),
        "books": RW.books(rng),
        "fabric": RW.fabric(rng, base=c255()),
        "ball": RW.patterned_ball(rng, a=c255(), b=c255()),
    }
    files = {}
    for k, img in made.items():
        p = folder / f"{k}.png"
        cv2.imwrite(str(p), cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        files[k] = str(p)
    return files


# ------------------------------------------------------------------ paths
def _path(rng, start_far=True):
    """A floor path: back and forth / circle / waypoints / stop-and-go / approach; 0.05-0.8 m/s."""
    kind = rng.choice(["line", "circle", "waypoints", "stopgo", "approach"])
    speed = float(rng.uniform(0.05, 0.8))
    c = np.array([rng.uniform(0.7, 2.2), rng.uniform(-0.8, 0.8)])
    if kind == "circle":
        r = rng.uniform(0.15, 0.6)
        w = speed / r * rng.choice([-1, 1])
        ph = rng.uniform(0, 2 * np.pi)
        return lambda t: c + r * np.array([np.cos(w * t + ph), np.sin(w * t + ph)])
    if kind == "approach":
        d = rng.normal(0, 1, 2)
        d = np.array([-abs(d[0]) - 0.3, d[1]])
        d /= np.linalg.norm(d)
        c = np.array([rng.uniform(1.8, 2.8), rng.uniform(-0.6, 0.6)])
        # towards the robot and back along d, 1.6 m each way
        return lambda t: c + d * 0.8 * (1 + RW._tri(np.pi / 2 * speed * t / 0.8 - np.pi / 2))
    pts = c + rng.uniform(-0.7, 0.7, (int(rng.integers(2, 6)), 2))
    if kind == "line":
        pts = np.array([pts[0], pts[1], pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    seg = np.maximum(seg, 1e-3)
    cum = np.r_[0, np.cumsum(seg)]
    pauses = rng.uniform(0.5, 2.0, len(pts)) if kind == "stopgo" else np.zeros(len(pts))

    def f(t):
        # time along the polyline with pauses at the corners, going round again
        s, k, tt = 0.0, 0, t
        period = cum[-1] / speed + pauses[: len(seg)].sum()
        tt = tt % period
        for i in range(len(seg)):
            run = seg[i] / speed
            if tt < pauses[i]:
                return pts[i]
            tt -= pauses[i]
            if tt < run:
                return pts[i] + (pts[i + 1] - pts[i]) * tt / run
            tt -= run
        return pts[-1]

    return f


def _mover(rng, files, target_rgb=None):
    kind = KINDS[int(rng.integers(len(KINDS)))]
    a = float(rng.uniform(0.03, 0.09))
    size = {GEOM.mjGEOM_SPHERE: [a, 0, 0], GEOM.mjGEOM_BOX: list(rng.uniform(0.025, 0.09, 3)), GEOM.mjGEOM_ELLIPSOID: list(rng.uniform(0.025, 0.09, 3)),
            GEOM.mjGEOM_CAPSULE: [a * 0.6, float(rng.uniform(0.02, 0.07)), 0], GEOM.mjGEOM_CYLINDER: [a, float(rng.uniform(0.02, 0.08)), 0]}[kind]
    half_h = {GEOM.mjGEOM_SPHERE: size[0], GEOM.mjGEOM_BOX: size[2], GEOM.mjGEOM_ELLIPSOID: size[2], GEOM.mjGEOM_CAPSULE: size[0] + size[1], GEOM.mjGEOM_CYLINDER: size[1]}[kind]
    look = rng.choice(list(files)) if rng.random() < 0.4 else None
    if look in ("wood", "tiles", "plaster", "plain"):
        look = "ball"
    rgba = _rand_rgb(rng) + [1.0] if target_rgb is None else list(target_rgb) + [1.0]
    walker = kind == GEOM.mjGEOM_BOX and rng.random() < 0.35
    return dict(kind=kind, size=[float(x) for x in size], half_h=float(half_h), look=look, rgba=rgba, walker=walker, path=_path(rng),
                lift=float(rng.uniform(0.05, 0.25)) if rng.random() < 0.1 else 0.0)


# ------------------------------------------------------------------ the room
def scene(seed: int, tex_root: Path):
    rng = np.random.default_rng([seed, 42])
    files = _textures(rng, tex_root / f"s{seed}")
    target = _mover(rng, files)
    rival = _mover(rng, files) if rng.random() < 0.4 else None
    ts = np.arange(0, T.DURATION + 1e-6, 0.1)
    swept = np.array([target["path"](t) for t in ts] + ([rival["path"](t) for t in ts] if rival else []))
    floor = rng.choice(["wood", "carpet", "tiles", "plain"])
    refl = {"wood": rng.uniform(0, 0.1), "tiles": rng.uniform(0, 0.2)}.get(floor, rng.uniform(0, 0.03))
    items = []
    for _ in range(int(rng.integers(3, 11))):
        kind = [GEOM.mjGEOM_BOX, GEOM.mjGEOM_BOX, GEOM.mjGEOM_CYLINDER, GEOM.mjGEOM_SPHERE][int(rng.integers(4))]
        sx, sy, sz = rng.uniform(0.04, 0.4), rng.uniform(0.04, 0.5), rng.uniform(0.03, 0.45)
        for _try in range(30):
            p = np.array([rng.uniform(0.5, 3.5), rng.uniform(-2.0, 2.0)])
            reach = np.hypot(sx, sy) + 0.12
            if np.linalg.norm(swept - p, axis=1).min() > reach and np.hypot(*p) > reach + 0.6:
                break
        else:
            continue
        size = {GEOM.mjGEOM_BOX: [sx, sy, sz], GEOM.mjGEOM_CYLINDER: [sx, sz, 0], GEOM.mjGEOM_SPHERE: [sx, 0, 0]}[kind]
        z = {GEOM.mjGEOM_SPHERE: sx}.get(kind, sz)
        r = rng.random()
        look = target["rgba"] if r < 0.15 else (rng.choice(["cardboard", "books", "fabric", "wood"]) if r < 0.45 else _rand_rgb(rng) + [1.0])
        items.append((kind, [float(p[0]), float(p[1]), float(z)], [float(x) for x in size], look))
    walls = dict(back=float(rng.uniform(2.6, 4.0)), side=float(rng.choice([-1, 1]) * rng.uniform(1.3, 2.5)), have=rng.random() < 0.85)
    lights = dict(win_dir=[float(rng.uniform(-0.3, 0.4)), float(rng.uniform(0.5, 1.0) * rng.choice([-1, 1])), float(-rng.uniform(0.3, 0.8))],
                  win=float(rng.uniform(0.08, 0.35)), lamp_pos=[float(rng.uniform(0.5, 2.5)), float(rng.uniform(-1, 1)), float(rng.uniform(1.6, 2.4))],
                  lamp=float(rng.uniform(0.05, 0.3)), head=float(rng.uniform(0.18, 0.42)), amb=float(rng.uniform(0.12, 0.3)), drift=rng.random() < 0.3)
    floor_m = float(rng.uniform(0.8, 2.5))

    def edit(spec):
        mats = {}

        def mat(name, rep=1.0):
            if name not in mats:
                t = spec.add_texture(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=files[name])
                m = spec.add_material(name=f"mat_{name}", texuniform=True, texrepeat=[rep, rep], specular=0.15, shininess=0.3)
                m.textures = ["", f"tex_{name}"] + [""] * 8
                mats[name] = m.name
            return mats[name]

        texture = next(x for x in spec.textures if x.name == "groundplane")
        texture.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
        texture.file = files[floor]
        material = next(x for x in spec.materials if x.name == "groundplane")
        material.texrepeat = [RW.FLOOR_REP / floor_m] * 2
        material.specular, material.shininess, material.texuniform = 0.15, 0.3, True
        material.reflectance = float(refl)
        wb = spec.worldbody
        if walls["have"]:
            wb.add_geom(type=GEOM.mjGEOM_BOX, pos=[walls["back"], 0, 1.0], size=[0.02, 3.0, 1.0], material=mat("plaster"), contype=0, conaffinity=0)
            wb.add_geom(type=GEOM.mjGEOM_BOX, pos=[1.0, walls["side"], 1.0], size=[3.0, 0.02, 1.0], material=mat("plaster"), contype=0, conaffinity=0)
        for kind, pos, size, look in items:
            g = dict(type=kind, pos=pos, size=size, contype=0, conaffinity=0)
            if isinstance(look, str):
                g["material"] = mat(look, 2.0)
            else:
                g["rgba"] = look
            wb.add_geom(**g)
        for name, mv in (("target", target), ("rival", rival)):
            if mv is not None and mv["look"] is not None:
                mat(mv["look"], 2.0)
        win = wb.add_light(pos=[1.0, -2.5, 1.4], dir=lights["win_dir"], diffuse=[lights["win"]] * 3, castshadow=True)
        win.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        lamp = wb.add_light(pos=lights["lamp_pos"], dir=[0, 0, -1], diffuse=[lights["lamp"], lights["lamp"] * 0.85, lights["lamp"] * 0.6], castshadow=True, cutoff=70, exponent=2)
        lamp.type = mujoco.mjtLightType.mjLIGHT_SPOT
        for l in (win, lamp):
            l.softness = 0.5
        spec.visual.quality.shadowsize = 4096
        spec.visual.headlight.diffuse = [lights["head"]] * 3
        spec.visual.headlight.ambient = [lights["amb"]] * 3
        # the movers (no default clutter: track_sim.build_model's fixed boxes are not used here)
        for name in ("rival", "target"):
            b = wb.add_body(name=name, mocap=True, pos=[5, 0, 0.2] if name == "rival" else [1, 0, 0.2])
            b.add_geom(type=GEOM.mjGEOM_SPHERE, size=[0.04, 0, 0], rgba=[1, 1, 1, 1], contype=0, conaffinity=0)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * T.WIDTH, 2 * T.HEIGHT

    spec = mujoco.MjSpec.from_file(str(T.SCENE))
    edit(spec)
    model = spec.compile()
    geoms = {}
    for name, mv in (("target", target), ("rival", rival)):
        g = int(model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)])
        geoms[name] = g
        if mv is None:
            continue
        model.geom_type[g], model.geom_size[g], model.geom_rgba[g] = mv["kind"], mv["size"], mv["rgba"]
        if mv["look"] is not None:
            model.geom_matid[g] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"mat_{mv['look']}")
            model.geom_rgba[g] = [1, 1, 1, 1]
    info = dict(floor=str(floor), refl=float(refl), n_items=len(items), rival=rival is not None, target_kind=int(target["kind"]),
                target_walker=bool(target["walker"]), target_look=str(target["look"]), lights=lights)
    return model, geoms, target, rival, info, rng


# ------------------------------------------------------------------ the robot's own motion
def trunk_plan(rng):
    """Segments of 1-4 s: stand / walk (vx) / turn (vyaw) / both; a gait (bob, sway, pitch) while moving."""
    segs, t = [], 0.0
    while t < T.DURATION + 1:
        d = float(rng.uniform(1, 4))
        mode = rng.choice(["stand", "walk", "turn", "both"], p=[0.35, 0.25, 0.2, 0.2])
        vx = float(rng.uniform(-0.15, 0.25)) if mode in ("walk", "both") else 0.0
        w = float(rng.uniform(-0.8, 0.8)) if mode in ("turn", "both") else 0.0
        segs.append((t, t + d, vx, w))
        t += d
    gait = dict(f=float(rng.uniform(1.5, 2.5)), bob=float(rng.uniform(0.002, 0.006)), roll=np.radians(rng.uniform(0.5, 2.5)), pitch=np.radians(rng.uniform(0.3, 1.5)))
    return segs, gait


class Trunk:
    def __init__(self, model, data, segs, gait):
        self.m, self.d, self.segs, self.gait = model, data, segs, gait
        self.x0 = data.qpos[:7].copy()
        self.xy, self.yaw, self.last_t = self.x0[:2].copy(), 0.0, 0.0
        q = self.x0[3:7]
        self.yaw0 = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        self.phase = 0.0

    def at(self, t):
        dt = t - self.last_t
        self.last_t = t
        vx, w = next(((s[2], s[3]) for s in self.segs if s[0] <= t < s[1]), (0.0, 0.0))
        moving = abs(vx) > 1e-6 or abs(w) > 1e-6
        self.yaw += w * dt
        heading = self.yaw0 + self.yaw
        self.xy += vx * dt * np.array([np.cos(heading), np.sin(heading)])
        if moving:
            self.phase += 2 * np.pi * self.gait["f"] * dt
        g = self.gait if moving else dict(bob=0, roll=0, pitch=0)
        z = self.x0[2] + g["bob"] * np.cos(2 * self.phase)
        roll, pitch = g["roll"] * np.sin(self.phase), g["pitch"] * np.sin(2 * self.phase)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([roll, pitch, heading]), "xyz")
        self.d.qpos[:3] = [self.xy[0], self.xy[1], z]
        self.d.qpos[3:7] = quat


def _cam_pose(data, head):
    """World camera pose in cv2 axes: R_cw (world -> camera), c (centre)."""
    return S @ data.cam_xmat[head.cam].reshape(3, 3).T, data.cam_xpos[head.cam].copy()


# ------------------------------------------------------------------ one scene
def make(seed: int, out: Path):
    model, geoms, target, rival, info, rng = scene(seed, out / "tex")
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("STAND").qpos
    mujoco.mj_forward(model, data)
    head = T.Head(model, data)
    segs, gait = trunk_plan(rng)
    trunk = Trunk(model, data, segs, gait)
    sensors = RobotSensors(model, data, head, np.random.default_rng([seed, 36]), FPS)
    sensors.tick(0.0)
    sensors.read(0.0)
    sensors.prev_pose = None
    seg_r = mujoco.Renderer(model, height=T.HEIGHT, width=T.WIDTH)
    seg_r.enable_segmentation_rendering()
    plain_r = mujoco.Renderer(model, height=T.HEIGHT, width=T.WIDTH)
    floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    robot_bodies = {b for b in range(model.nbody) if model.body_rootid[b] == 1}
    walk = H_walk = None
    on_drift = RW.drift if info["lights"]["drift"] else None
    dt = 1.0 / FPS
    substeps = max(1, round(T.SERVO_HZ * dt))
    err = np.zeros(2)  # the follower's aim error (rad, slowly wandering)
    look_until, look_goal = -1.0, None
    rec = {k: [] for k in ("rgb", "label", "rel", "step", "normal", "height", "cov", "R_true", "t_true", "target_uv", "target_vis", "trunk_xy", "head_q")}
    prev_pose = None
    n = int(T.DURATION * FPS)
    for frame in range(n):
        t = frame * dt
        for name, mv in (("target", target), ("rival", rival)):
            if mv is None:
                continue
            xy = mv["path"](t)
            z = mv["half_h"] + (mv["lift"] * (0.5 + 0.5 * np.sin(2.3 * t)) if mv["lift"] else 0.0)
            data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]] = [xy[0], xy[1], z]
            if mv["walker"]:
                ph = np.sin(4.0 * t)
                s0 = np.array(mv["size"])
                model.geom_size[geoms[name]] = [s0[0] * (1 + 0.4 * ph), s0[1] * (1 - 0.3 * ph), s0[2]]
        if on_drift:
            on_drift(model, t)
        trunk.at(t)
        mujoco.mj_forward(model, data)
        # the picture: as track_sim (sharp render, area-averaged); stored at half size; noise is added when training
        fine = head.rgb_sharp().astype(np.float32)
        rgb = cv2.resize(fine, (T.WIDTH, T.HEIGHT), interpolation=cv2.INTER_AREA)
        # labels from the truth
        seg_r.update_scene(data, camera=head.cam)
        sg = seg_r.render()
        gid, gtype = sg[..., 0], sg[..., 1]
        is_geom = gtype == mujoco.mjtObj.mjOBJ_GEOM
        cls = np.zeros(gid.shape, np.uint8)
        body_of = np.where(is_geom & (gid >= 0), model.geom_bodyid[np.clip(gid, 0, model.ngeom - 1)], -1)
        cls[is_geom] = 3
        cls[is_geom & (gid == floor_geom)] = 2
        cls[np.isin(body_of, list(robot_bodies))] = 4
        for name, mv in (("target", target), ("rival", rival)):
            if mv is not None:
                cls[is_geom & (gid == geoms[name])] = 1
        # the movers' own light: their shadows and reflections, i.e. what changes when they are taken away, apart from
        # their own pixels (a still thing's shadow does not move and is not wanted here)
        plain_r.update_scene(data, camera=head.cam)
        with_movers = plain_r.render().astype(np.float32)
        kept = data.mocap_pos.copy()
        data.mocap_pos[:] = [0.0, 0.0, -50.0]
        mujoco.mj_kinematics(model, data)
        plain_r.update_scene(data, camera=head.cam)
        without = plain_r.render().astype(np.float32)
        data.mocap_pos[:] = kept
        mujoco.mj_kinematics(model, data)
        light = (np.abs(with_movers - without).max(-1) > LIGHT_DIFF) & ((cls & 7) != 1)
        label = cls | (light.astype(np.uint8) << 3)
        # the sensors' camera step: rotation from the robot's own sensors; translation, floor from the truth + errors
        rel, step_head, normal_k, height_k = sensors.read(t)
        R_cw, c = _cam_pose(data, head)
        if prev_pose is None:
            R_true, t_true = np.eye(3), np.zeros(3)
        else:
            R_true = R_cw @ prev_pose[0].T
            t_true = R_cw @ (prev_pose[1] - c)
        moved = 0.0 if prev_pose is None else float(np.linalg.norm(trunk_disp))
        step = t_true + rng.normal(0, 1, 3) * np.sqrt(np.diag(declared_cov(sensors))[3:]) + (rng.normal(0, ODO_SCALE_SD) * t_true if moved > 0 else 0) + rng.normal(0, ODO_SD, 3) * (moved > 0)
        down = R_cw @ np.array([0.0, 0.0, -1.0])
        tilt = cv2.Rodrigues(rng.normal(0, TILT_SD, 3))[0]
        normal = tilt @ down
        height = float(c[2] + rng.normal(0, HEIGHT_SD))
        cov = declared_cov(sensors)
        cov[3:, 3:] += np.eye(3) * (ODO_SD**2 + (ODO_SCALE_SD * np.linalg.norm(t_true)) ** 2) * (moved > 0)
        prev_pose = (R_cw, c)
        tu, tv, vis = head.project(data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")]])
        for k, v in (("rgb", cv2.resize(rgb, HALF, interpolation=cv2.INTER_AREA).astype(np.uint8)),
                     ("label", _half_label(label)), ("rel", rel), ("step", step), ("normal", normal), ("height", height), ("cov", cov),
                     ("R_true", R_true), ("t_true", t_true), ("target_uv", (tu, tv)), ("target_vis", vis), ("trunk_xy", trunk.xy.copy()),
                     ("head_q", [data.qpos[a] for a in head.qadr])):
            rec[k].append(np.asarray(v))
        # the head: follows the target with a tracker's error, or looks around for a while
        err = 0.95 * err + rng.normal(0, np.radians(0.7), 2)
        if t >= look_until and rng.random() < 0.02:
            look_until = t + float(rng.uniform(0.7, 2.5))
            look_goal = head.home + np.array([rng.uniform(-0.4, 0.6), rng.uniform(-1.2, 1.2)])
        if t < look_until:
            head.target = look_goal
        else:
            aim = data.mocap_pos[model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")]] - data.cam_xpos[head.cam]
            aim /= np.linalg.norm(aim)
            side = np.cross(aim, [0, 0, 1.0])
            side /= max(np.linalg.norm(side), 1e-9)
            up = np.cross(side, aim)
            aim = aim + err[0] * side + err[1] * up
            head.steer(aim / np.linalg.norm(aim))
        before = data.qpos[:2].copy()
        for i in range(substeps):
            ts = t + (i + 1) * dt / substeps
            head.servo_tick()
            trunk.at(ts)
            mujoco.mj_kinematics(model, data)
            sensors.tick(ts)
        trunk_disp = data.qpos[:2] - before
    arrays = {k: np.stack(v) for k, v in rec.items()}
    K_half = head.K.copy()
    K_half[:2] *= 0.5
    np.savez_compressed(out / f"s{seed}.npz", K_full=head.K, K_half=K_half, info=np.array(repr(info)), **arrays)
    return arrays, info


def _half_label(label):
    """Half size by the majority of each 2x2 block's class, light if any of the four is."""
    h, w = label.shape
    b = label[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
    cls = b & 7
    counts = np.stack([(cls == k).sum(-1) for k in range(5)], -1)
    # a moving solid wins ties (small things must not vanish at half size)
    counts[..., 1] = counts[..., 1] * 2 + (counts[..., 1] > 0)
    out = counts.argmax(-1).astype(np.uint8)
    return out | ((b & 8).max(-1) > 0).astype(np.uint8) << 3


def preview(arrays, path, frames=(0, 45, 90, 135, 179)):
    """Each chosen frame: picture | labels (moving red, floor blue-grey, still green, robot yellow, light white dots)."""
    col = np.array([[30, 30, 30], [230, 40, 40], [90, 110, 150], [60, 160, 70], [230, 200, 40]], np.uint8)
    rows = []
    for f in frames:
        f = min(f, len(arrays["rgb"]) - 1)
        rgb, lab = arrays["rgb"][f], arrays["label"][f]
        c = col[lab & 7].copy()
        light = (lab & 8) > 0
        c[light] = (0.5 * c[light] + 0.5 * 255).astype(np.uint8)
        pair = np.hstack([rgb, np.full((rgb.shape[0], 3, 3), 255, np.uint8), c])
        cv2.putText(pair, f"f{f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rows.append(pair)
    cv2.imwrite(str(path), cv2.cvtColor(np.hstack(rows), cv2.COLOR_RGB2BGR))
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for a in sys.argv[2:]:
        seed = int(a)
        assert seed >= 1000, "training seeds start at 1000 (evaluation runs use 300-321)"
        arrays, info = make(seed, out)
        print(seed, info, flush=True)
        print(preview(arrays, out / f"s{seed}_preview.png"), flush=True)
