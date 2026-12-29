#!/usr/bin/env python3
"""Stage 1: a standing duck follows a moving object with its head, and is scored against the truth.

The body is posed, not simulated: no policy, no balance, trunk fixed. Head joints follow their
targets through a rate limit and a lag. The tracker sees only pixels, gyro and ToF; true positions
are used for scoring and never handed to it.

  python track_sim.py --scenario all
  python track_sim.py --scenario circle --fps 5 --video
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import os
import cv2
import mujoco
import numpy as np

from background import BackgroundLayer
from ego_motion import EgoMotion, floor_range
from gaze import GazeScheduler
from net_clue import NetClue
from scene_tracker import SceneTracker, SurfaceNet
from tracker import FLAGS, MotionTracker, WorldKalman

SCENE = Path.home() / "MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml"
OUT = Path(__file__).parent / "runs"
# 036: the real head camera is mounted a quarter turn off and the robot's video service turns the stream upright
# (mediad --rotate 90) before anything uses it. The simulated camera is turned the same quarter turn about its view
# axis (Head.__init__), so every algorithm gets an UPRIGHT image: 360 wide x 640 tall (the sensor's 640 x 360 on its side).
from frame_size import HEIGHT, WIDTH  # 360 wide x 640 tall
SENSOR_LONG = HEIGHT  # px along the sensor's long side, which the horizontal field of view below is measured along (640 at full size)
HFOV_DEG = 62.0  # IMX219 (sensor's long side), from microduck's docs/ideas/autonomous_behavior.md
SERVO_HZ = 50
MAX_JOINT_SPEED = 5.0  # rad/s, assumed for an XL330 under the head's load
SERVO_LAG = 0.4  # per servo tick
YAW_LIMIT = np.pi / 2  # robot.look's own reach
PITCH_LIMIT = (-0.9, 1.0)
GAIN = 0.6
LEAD_FRAMES = 2.0
RIVAL_RATE = 2.1680
GYRO_NOISE = np.radians(0.5)  # rad/s, per axis
PIXEL_NOISE = 3.0
TOF_NOISE = 0.015  # m
TOF_DROPOUT = 0.15
JOINT_POSITION_NOISE = 0.002  # m per frame, the camera translation worked out from the joints
TOF_MAX = 3.5  # m
FLOOR_Z = 0.03  # m; a reading below this is the floor
FLOOR_MARGIN = 0.04  # m; ToF noise, against the nearest floor in the zone
TOF_ZONE = np.radians(45.0 / 8)  # one zone of an 8x8 sensor with a 45 degree field


def circle(t):
    a = 0.45 * t
    return np.array([1.0 + 0.3 * np.cos(a), 0.45 * np.sin(a), 0.12 + 0.05 * np.sin(2 * a)])


def crossing(t):
    y = 0.75 * (2 / np.pi) * np.arcsin(np.sin(0.75 * t + 1.2))  # to and fro, about 0.35 m/s
    return np.array([1.1, y, 0.15])


def fast(t):
    y = 0.7 * np.sin(1.3 * t)
    return np.array([0.9, y, 0.12 + 0.06 * np.sin(2.1 * t)])


def approach(t):
    d = 1.5 - 0.08 * t
    return np.array([d, 0.25 * np.sin(0.8 * t), 0.1])


def rolling(t):
    return np.array([0.75 + 0.1 * np.sin(0.4 * t), 0.5 * np.sin(0.7 * t), 0.035])


def parked(t):
    return np.array([1.1, 0.1, 0.1])


SCENARIOS = {"static": parked, "static_scan": parked, "two_objects": fast, "circle": circle, "crossing": crossing, "fast": fast, "approach": approach, "rolling": rolling, "low_contrast": circle}
RED = [0.85, 0.2, 0.1, 1]
TARGET_RGBA = {"low_contrast": [0.2, 0.3, 0.42, 1]}  # close to the floor's own blues
DURATION = 12.0
VIDEO_FPS = 15
START_DELAY = 0.0


def build_model(rgba: list[float], edit_spec=None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if edit_spec is not None:
        edit_spec(spec)
    # The rival in two_objects: the slow one. Parked behind the wall in every other scenario.
    rival = spec.worldbody.add_body(name="rival", mocap=True, pos=[5, 0, 0.2])
    rival.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0], rgba=[0.1, 0.7, 0.2, 1], contype=0, conaffinity=0)
    body = spec.worldbody.add_body(name="target", mocap=True, pos=[1, 0, 0.2])
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.035, 0, 0], rgba=rgba, contype=0, conaffinity=0
    )
    # Things that do not move, so that a detector which fires on the background gets caught.
    clutter = [([1.8, 0.7, 0.2], [0.15, 0.15, 0.2], [0.7, 0.6, 0.3, 1]), ([2.0, -0.8, 0.3], [0.2, 0.1, 0.3], [0.2, 0.5, 0.4, 1])]
    clutter += [([1.4, -0.3, 0.05], [0.05, 0.05, 0.05], [0.8, 0.8, 0.8, 1]), ([2.6, 0.1, 0.4], [0.5, 0.05, 0.4], [0.4, 0.3, 0.6, 1])]
    for pos, size, rgba in clutter:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba, contype=0, conaffinity=0)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2 * WIDTH, 2 * HEIGHT
    return spec.compile()


class Head:
    """Camera, ToF and the two head joints used for gaze."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.m, self.d = model, data
        self.cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        # The model's camera faces backwards; same 180 degree fix as sim/camera.py in microduck_rl.
        fixed = np.zeros(4)
        mujoco.mju_mulQuat(fixed, model.cam_quat[self.cam], np.array([0.0, 1.0, 0.0, 0.0]))
        model.cam_quat[self.cam] = fixed
        # 036: a quarter turn about the camera's view axis, so that the world's up is the image's up (the sideways
        # camera had its right along the world's down)
        upright = np.zeros(4)
        mujoco.mju_mulQuat(upright, model.cam_quat[self.cam], np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]))
        model.cam_quat[self.cam] = upright
        fy = (SENSOR_LONG / 2) / np.tan(np.radians(HFOV_DEG / 2))
        model.cam_fovy[self.cam] = np.degrees(2 * np.arctan((HEIGHT / 2) / fy))
        self.K = np.array([[fy, 0, WIDTH / 2], [0, fy, HEIGHT / 2], [0, 0, 1.0]])
        self.body = model.cam_bodyid[self.cam]
        self.tof_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tof")
        self.joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("head_pitch", "head_yaw")]
        self.qadr = [model.jnt_qposadr[j] for j in self.joints]
        self.dof = [model.jnt_dofadr[j] for j in self.joints]
        self.home = np.array([data.qpos[a] for a in self.qadr])
        self.target = self.home.copy()
        self.renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
        self.sharp_renderer = None

    def rgb_sharp(self) -> np.ndarray:
        """The sensor's real resolution; `rgb` is what peripheral vision works from."""
        if self.sharp_renderer is None:
            self.sharp_renderer = mujoco.Renderer(self.m, height=2 * HEIGHT, width=2 * WIDTH)
        self.sharp_renderer.update_scene(self.d, camera=self.cam)
        return self.sharp_renderer.render()

    def rgb(self) -> np.ndarray:
        self.renderer.update_scene(self.d, camera=self.cam)
        return self.renderer.render()

    def R(self) -> np.ndarray:
        """Camera to world, in MuJoCo's camera axes (+x right, +y up, -z forward)."""
        return self.d.cam_xmat[self.cam].reshape(3, 3).copy()

    def ray_world(self, u: float, v: float) -> np.ndarray:
        x, y = (u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]
        ray = self.R() @ np.array([x, -y, -1.0])
        return ray / np.linalg.norm(ray)

    def project(self, world: np.ndarray) -> tuple[float, float, bool]:
        p = self.R().T @ (world - self.d.cam_xpos[self.cam])
        if p[2] >= 0:
            return 0.0, 0.0, False
        u = self.K[0, 2] + self.K[0, 0] * p[0] / -p[2]
        v = self.K[1, 2] - self.K[1, 1] * p[1] / -p[2]
        return u, v, 0 <= u < WIDTH and 0 <= v < HEIGHT

    def tof(self, ray: np.ndarray, rng: np.random.Generator) -> float | None:
        """Nearest return in one zone around `ray`, five rays standing in for a wide beam."""
        if rng.random() < TOF_DROPOUT:
            return None
        origin = self.d.site_xpos[self.tof_site]
        side = np.cross(ray, [0.0, 0.0, 1.0])
        side /= np.linalg.norm(side)
        up = np.cross(side, ray)
        spread = np.tan(TOF_ZONE / 2)
        best = np.inf
        geom = np.zeros(1, dtype=np.int32)
        for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            direction = ray + spread * (a * side + b * up)
            direction /= np.linalg.norm(direction)
            hit = mujoco.mj_ray(self.m, self.d, origin, direction, None, 1, self.body, geom)
            if 0 < hit < best:
                best = hit
        return None if best > TOF_MAX else float(best + rng.normal(0, TOF_NOISE))

    def steer(self, world_dir: np.ndarray) -> None:
        """Turn the optical axis towards `world_dir` with the two gaze joints."""
        axis = -self.R()[:, 2]
        rotation = np.cross(axis, world_dir)
        jacr = np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, None, jacr, self.body)
        J = jacr[:, self.dof]
        step = np.linalg.solve(J.T @ J + 1e-3 * np.eye(2), J.T @ rotation)
        now = np.array([self.d.qpos[a] for a in self.qadr])
        self.target = now + GAIN * step
        self.target[0] = np.clip(self.target[0], self.home[0] + PITCH_LIMIT[0], self.home[0] + PITCH_LIMIT[1])
        self.target[1] = np.clip(self.target[1], -YAW_LIMIT, YAW_LIMIT)

    def servo_tick(self) -> None:
        limit = MAX_JOINT_SPEED / SERVO_HZ
        for adr, goal in zip(self.qadr, self.target):
            self.d.qpos[adr] += np.clip(SERVO_LAG * (goal - self.d.qpos[adr]), -limit, limit)


def make_nanotrack() -> cv2.TrackerNano:
    params = cv2.TrackerNano_Params()
    params.backbone = str(Path(__file__).parent / "models/nanotrack/nanotrack_backbone_sim.onnx")
    params.neckhead = str(Path(__file__).parent / "models/nanotrack/nanotrack_head_sim.onnx")
    return cv2.TrackerNano_create(params)


def rotvec_matrix(v: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(v)[0]


def run(name: str, fps: float, seed: int, video: bool, model: mujoco.MjModel, v2: bool = False, layer_mode: str = "veto", motion_cut: bool = True, nano: bool = True, on_frame=None, stem: str | None = None, net: bool = True, sharp: bool = True, scene: bool = False, surface: bool = True, recorder=None, **tracker_args) -> dict:
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)  # GrabCut starts from a random clustering
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("STAND").qpos
    mujoco.mj_forward(model, data)
    head = Head(model, data)
    # (2026-11-17) another frame rate: the tracker's counts that stand for a time are kept in seconds (as at 15 Hz);
    # counts of sightings (evidence) and pixel tolerances stay as they are
    if abs(fps - 15.0) > 1e-6:
        for key, at15 in (("switch_cooldown", 20), ("motion_timeout", 12), ("ignore_frames", 20), ("remember_frames", 60),
                          ("still_frames", 45), ("max_misses", 12)):
            tracker_args.setdefault(key, max(1, round(at15 * fps / 15.0)))
    LITE = os.environ.get("LITE") == "1"  # (2026-11-16, design 041) the online lite pipeline
    NETMODE = os.environ.get("LITE_NET")  # (2026-11-17, design 042/043) the lite tracker with the on-board net
    net_runner = None
    if LITE and NETMODE:
        from motion_net import Runner
        from net_tracker import NetTracker

        tracker = NetTracker(head.K, **tracker_args)
        net_runner = Runner(NETMODE)
        prev_noisy = None
    elif LITE:
        from lite_tracker import LiteTracker

        tracker = LiteTracker(head.K, **tracker_args)
    else:
        tracker = SceneTracker(head.K, **tracker_args) if scene else MotionTracker(head.K, **tracker_args)
    lite_net = {"n": 0, "ms": [], "map": None, "light": None}
    kalman = WorldKalman()
    path = SCENARIOS[name]
    dt = 1.0 / fps
    substeps = max(1, round(SERVO_HZ * dt))
    S = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes to cv2's
    OUT.mkdir(exist_ok=True)
    stem = stem or f"{name}_{fps:g}hz_s{seed}" + ("_v2" if v2 else "")
    ego = EgoMotion(head.K)
    from flow_parsing import FlowParsing  # 036e: the camera map from the whole picture, sensors as priors

    flow = FlowParsing(head.K, GYRO_NOISE * np.sqrt(1.0 / fps), JOINT_POSITION_NOISE)
    from sensor_model import RobotSensors  # 036h: the camera step as the real robot's sensors give it

    sensors = RobotSensors(model, data, head, np.random.default_rng([seed, 36]), fps)
    sensors.tick(0.0)
    layer = BackgroundLayer(head.K)
    if v2 and motion_cut:
        tracker.motion_marks = layer.marks
    if v2 and nano:
        tracker.make_follower = make_nanotrack
    real_sizes: list[float] = []
    clue = NetClue(head.K) if v2 and net and not scene and not surface else None
    surface_net = SurfaceNet() if v2 and net and not scene and surface else None
    if surface_net is not None:
        tracker.object_map_includes_still = True
        tracker.use_edge_regions = True
    truth_renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    truth_renderer.enable_segmentation_rendering()
    target_geom = int(model.body_geomadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")])
    _, _, floor_normal, floor_height = sensors.read(0.0)  # the robot's own idea of the floor
    sensors.prev_pose = None
    continuous: list[bool] = []
    gaze = GazeScheduler(fps)
    camera_before = data.cam_xpos[head.cam].copy()
    static_votes: list[bool] = []
    verdicts: dict[str, int] = {}
    log = (OUT / f"{stem}.jsonl").open("w")
    writer = None
    if video:
        # Always 15 fps on disk, each frame held as long as it lasted: players choke on a 2 fps file.
        writer = cv2.VideoWriter(str(OUT / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), VIDEO_FPS, (WIDTH, HEIGHT))
    R_prev = head.R()
    last_range = None
    floor_votes: list[bool] = []
    prev_truth = path(0.0)
    rows = []
    for frame in range(int(DURATION * fps)):
        t = frame * dt
        truth = path(t)
        truth_vel = (truth - prev_truth) / dt
        prev_truth = truth
        tr = RIVAL_RATE * t  # the rival in two_objects: 5x slower than the target (user, 2026-11-05)
        data.mocap_pos[0] = (0.95, 0.15 * np.sin(0.5 * tr) - 0.05, 0.14 + 0.1 * np.sin(0.3 * tr)) if name == "two_objects" else (5, 0, 0.2)
        data.mocap_pos[1] = truth
        if on_frame is not None:
            on_frame(model, t)
        mujoco.mj_forward(model, data)

        fovea = None
        if v2 and sharp:
            fine = head.rgb_sharp().astype(np.float32)
            fovea = np.clip(fine + rng.normal(0, PIXEL_NOISE, fine.shape), 0, 255).astype(np.uint8)
            rgb = cv2.resize(fine, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.uint8)
        else:
            rgb = head.rgb()
        noisy = np.clip(rgb.astype(np.float32) + rng.normal(0, PIXEL_NOISE, rgb.shape), 0, 255).astype(np.uint8)
        R_now = head.R()
        # 036h: head encoders through the kinematic model, plus the trunk gyro (sensor_model.py); was a
        # gyro on the camera with fresh white noise per frame, which the robot does not have
        rel, sensor_step, sensor_normal, sensor_height = sensors.read(t)
        R_prev = R_now

        started = time.perf_counter()
        if v2 and LITE:
            was_tracking = tracker.tracking
            # the sensors' camera step only (gyro, joints, floor from the step before); the net every 3rd frame, timed
            # apart (it runs on the NPU on the robot)
            Rg, tj = rel, np.asarray(sensor_step, float)
            Hp = head.K @ (Rg + np.outer(tj, floor_normal) / max(float(floor_height), 1e-6)) @ np.linalg.inv(head.K)
            fn_prev, fh_prev = floor_normal, floor_height  # the floor of the step before (as the net was trained)
            floor_normal, floor_height = sensor_normal, sensor_height
            net_out = None
            if net_runner is not None:
                # the net every 2nd frame (the NPU at 7.5 Hz), on this frame and the one before; timed apart
                if prev_noisy is not None and lite_net["n"] % 2 == 0:
                    t_net = time.perf_counter()
                    net_out = net_runner(noisy, prev_noisy, Rg, tj, fn_prev, fh_prev, head.K)
                    lite_net["ms"].append((time.perf_counter() - t_net) * 1000)
                    started += time.perf_counter() - t_net
                prev_noisy = noisy
            elif surface_net is not None and lite_net["n"] % 3 == 0:
                t_net = time.perf_counter()
                lite_net["map"] = surface_net.objects(noisy)
                lite_net["light"] = surface_net.last_light
                lite_net["ms"].append((time.perf_counter() - t_net) * 1000)
                started += time.perf_counter() - t_net
            lite_net["n"] += 1
            from sensor_model import declared_cov

            cov6 = declared_cov(sensors)
            extra = {"net": net_out} if net_runner is not None else {}
            obs = tracker.update(noisy, rel, detect=True, H=Hp, up=(-sensor_normal)[:2], object_map=lite_net["map"], light_map=lite_net["light"], fovea=fovea,
                                 cam_t=tj, cam_t_cov=cov6[3:, 3:], **extra)
            took = (time.perf_counter() - started) * 1000
            # for the recorder: the camera step the lite tracker was given (the sensors' prediction)
            step = tj

            flow.R, flow.t, flow.prior_cov = Rg, tj, declared_cov(sensors)
            flow.cov, flow.used = flow.prior_cov, 0
        if v2 and LITE:
            pass
        elif v2:
            step = sensor_step
            camera_before = data.cam_xpos[head.cam].copy()
            box = (tracker.u, tracker.v, tracker.half * 1.5 + 8) if tracker.tracking else None
            gray = cv2.cvtColor(noisy, cv2.COLOR_RGB2GRAY)
            ego.update(gray, rel, step, box)
            object_map = surface_net.objects(noisy) if surface_net else None
            target_px = None
            if tracker.tracking and tracker.object_mask is not None:
                target_px = cv2.dilate(tracker.object_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            from sensor_model import declared_cov

            flow.prior_cov = declared_cov(sensors)  # the sensors' error this frame, from the kinematics (036h)
            flow.update(gray, rel, step, sensor_normal, sensor_height, surface_net.last_floor if surface_net else None, target_px)
            tracker.camera_t = flow.t
            tracker.H_rot = flow.H_step  # rotation only: the still test adds parallax itself
            tracker.map_cov_fn = flow.map_cov
            tracker.camera_step = (flow.R, flow.t, flow.cov, flow.floor_used)  # 037s: the still hypothesis's own error and parallax
            tracker.floor_map = surface_net.last_floor if surface_net else None  # 038: the floor anchors the still hypothesis
            layer.update(gray, rel, step, floor_normal, floor_height)
            floor_normal, floor_height = sensor_normal, sensor_height
        if not LITE:
            was_tracking = tracker.tracking
            obs = tracker.update(noisy, rel, detect=gaze.detect or gaze.phase.value == "track" or "detectalways" in FLAGS if v2 else True,  # detectalways (user, 2026-11-09): a target may be taken while the head turns or settles too; the still hypothesis carries the head's own motion
                                  H=(ego.H_step if os.environ.get("OLD_EGO_H") else flow.H_floor) if v2 else None, blobs=layer.blobs() if v2 and layer_mode == "blobs" and layer.ready else None, up=(-sensor_normal)[:2] if v2 else None, object_map=(object_map if v2 else surface_net.objects(noisy)) if surface_net else clue.update(noisy, rel) if clue else None, light_map=surface_net.last_light if surface_net else None, fovea=fovea)
            took = (time.perf_counter() - started) * 1000
        estimate = velocity = None
        if obs.state == "track" and obs.u is not None:
            ray = head.ray_world(obs.u, obs.v)
            reading = head.tof(ray, rng)
            last_range = reading if reading is not None else last_range
            if reading is not None:
                # A reflection has no body: the beam goes on to the floor, so the point sits on it.
                # A zone is wide: low down it sees the nearest floor in it, nearer than the ray's own.
                tof_height = float(data.site_xpos[head.tof_site][2])
                below = np.arcsin(np.clip(-ray[2], -1, 1)) + TOF_ZONE / 2
                nearest_floor = tof_height / np.sin(below) if below > 0.01 else np.inf
                on_floor = tof_height + ray[2] * reading < FLOOR_Z or reading > nearest_floor - FLOOR_MARGIN
                if v2:
                    tracker.belief.observe("reading_on_floor", bool(on_floor), 0.5)
                else:
                    floor_votes = (floor_votes + [on_floor])[-6:]
                    if sum(floor_votes) >= 3:
                        tracker.reject()
                        floor_votes = []
            if last_range is not None:
                estimate, velocity = kalman.update(data.cam_xpos[head.cam] + ray * last_range, dt)
            if v2:
                measured = None
                down = sensor_normal  # 036h: the robot's own floor, not the true pose
                if reading is not None:
                    measured = reading * (S @ R_now.T @ ray)[2]
                else:  # the object stands on the floor: its lowest pixel gives the range
                    side = down[:2] / max(np.linalg.norm(down[:2]), 1e-6)
                    measured = floor_range(head.K, obs.u + side[0] * obs.half_size, obs.v + side[1] * obs.half_size, down, sensor_height)
                if reading is not None:
                    tracker.range_now = measured
                # The floor is a plane: where the object meets it says how far away it is.
                side = down[:2] / max(np.linalg.norm(down[:2]), 1e-6)
                contact = floor_range(head.K, obs.u + side[0] * obs.half_size, obs.v + side[1] * obs.half_size, down, sensor_height)
                depth = None if reading is None else measured
                if depth is not None and contact is not None:
                    tracker.belief.observe("floor_contact_matches_range", abs(contact - depth) < max(0.08, 0.2 * depth), 0.3)
                if depth is None:
                    depth = contact
                if depth is not None and depth > 0:
                    real_size = 2.0 * obs.half_size * depth / head.K[0, 0]
                    real_sizes = (real_sizes + [real_size])[-15:]
                    if len(real_sizes) >= 8:
                        usual = float(np.median(real_sizes))
                        tracker.belief.observe("real_size_steady", abs(real_size - usual) < 0.35 * usual, 0.3)
                outline_now = tracker.object_mask
                carries_on = layer.continuity(outline_now) if layer.ready and layer_mode != "off" and outline_now is not None else None
                if carries_on is not None:
                    tracker.belief.observe("lines_run_through", carries_on > 0.5, 0.5)
                verdict = ego.verdict_at(obs.u, obs.v, obs.half_size, measured)
                verdicts[verdict.reason] = verdicts.get(verdict.reason, 0) + 1
                # 036d: the tracker's own point evidence is now the one source of this clue; the
                # same clue from here as well counted it twice (and with noise-made corners).
                # if verdict.moving is not None:
                #     tracker.belief.observe("camera_explains_it", not verdict.moving, 0.4)
                if not gaze.hold_head:
                    # Aim where it will be when the head gets there, as a hunter does.
                    lead = LEAD_FRAMES * fps / 15.0  # the same lead in seconds at any frame rate
                    aim_u = float(np.clip(obs.u + lead * tracker.vel[0], 0, WIDTH - 1))
                    aim_v = float(np.clip(obs.v + lead * tracker.vel[1], 0, HEIGHT - 1))
                    head.steer(head.ray_world(aim_u, aim_v))
            else:
                head.steer(ray)
        elif obs.state == "acquire":
            kalman.reset()
            last_range = None
            if name == "static_scan":  # the head looks around: nothing here moves but the camera
                head.target = head.home + np.array([0.15 * np.sin(1.1 * t), 0.45 * np.sin(0.7 * t)])

        tu, tv, visible = head.project(truth)
        # Scored against the rendered object itself, so any shape and any change of shape counts.
        mask_extra = mask_cover = None
        if obs.state == "track" and obs.u is not None and tracker.object_mask is not None:
            truth_renderer.update_scene(data, camera=head.cam)
            segments = truth_renderer.render()
            object_pixels = (segments[..., 0] == target_geom) & (segments[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            outline = tracker.object_mask > 0
            mask_extra = round(float((outline & ~object_pixels).sum() / max(1, outline.sum())), 3)
            mask_cover = round(float((outline & object_pixels).sum() / max(1, object_pixels.sum())), 3)
        err_deg = None
        ghost_err = {}
        if obs.u is not None:
            est_ray = head.ray_world(obs.u, obs.v)
            true_ray = truth - data.cam_xpos[head.cam]
            true_ray /= np.linalg.norm(true_ray)
            err_deg = float(np.degrees(np.arccos(np.clip(est_ray @ true_ray, -1, 1))))
            for key, z in (("mirror", -truth[2]), ("shadow", 0.0)):  # what a floor makes of the target
                ghost = np.array([truth[0], truth[1], z]) - data.cam_xpos[head.cam]
                ghost /= np.linalg.norm(ghost)
                ghost_err[key] = round(float(np.degrees(np.arccos(np.clip(est_ray @ ghost, -1, 1)))), 2)
        axis = -head.R()[:, 2]
        to_target = truth - data.cam_xpos[head.cam]
        off_axis = float(np.degrees(np.arccos(np.clip(axis @ to_target / np.linalg.norm(to_target), -1, 1))))
        row = {
            "t": round(t, 3),
            "state": obs.state,
            "u": obs.u,
            "v": obs.v,
            "score": round(obs.score, 3),
            "tracker_ms": round(took, 2),
            "bearing_err_deg": err_deg,
            "gaze_err_deg": off_axis,
            "clues": list(tracker.belief.heard) if v2 else [],
            "belief": [round(float(x), 3) for x in tracker.belief.odds] if v2 else [],
            "mask_extra": mask_extra,
            "mask_cover": mask_cover,
            "lock_path": getattr(tracker, "lock_path", None),
            "own_shift": getattr(tracker, "own_shift", None),
            "still_verdict": getattr(tracker, "explained_points", None),
            "drops": dict(getattr(tracker, "drops", {})),
            "flow_moving_pts": getattr(flow, "moving_points", None) if v2 else None,
            "ghost_err_deg": ghost_err,
            "visible": bool(visible),
            "est_pos": None if estimate is None else estimate.round(3).tolist(),
            "est_vel": None if velocity is None else velocity.round(3).tolist(),
            "est_speed": None if velocity is None else round(float(np.linalg.norm(velocity)), 3),
            "true_pos": truth.round(3).tolist(),
            "true_speed": round(float(np.linalg.norm(truth_vel)), 3),
            "range_true": round(float(np.linalg.norm(to_target)), 3),
            "head_q": [round(float(data.qpos[a]), 3) for a in head.qadr],
        }
        rows.append(row)
        if v2:
            now = np.array([data.qpos[a] for a in head.qadr])
            hunt = tracker.still_looking
            if hunt is not None:
                # The object is most likely where it was going: follow that, do not go searching.
                head.steer(head.ray_world(float(np.clip(hunt[0], 0, WIDTH - 1)), float(np.clip(hunt[1], 0, HEIGHT - 1))))
            elif was_tracking and not tracker.tracking:
                gaze.lost(now - head.home)
            else:
                gaze.step(tracker.tracking, bool(np.abs(head.target - now).max() < 0.02), any(c.hits >= 2 for c in tracker.candidates))
            if not tracker.tracking and tracker.still_looking is None:
                head.target = head.home + gaze.offset
            ego.roll_baseline(cv2.cvtColor(noisy, cv2.COLOR_RGB2GRAY))
        if recorder is not None:  # read-only: draws no random numbers, changes no state
            # what the tracker itself was given and worked out (036h): the sensors' readings as fed, and
            # the online camera map; from now on the only camera estimate (offline fit_camera retired)
            recorder.inputs = {'joint_step': np.asarray(step, float).copy(), 'flow_R': flow.R.copy(), 'flow_t': flow.t.copy(),
                               'flow_cov': flow.cov.copy(), 'flow_used': flow.used,
                               'flow_prior': flow.prior_cov.copy(), 'sensor_normal': sensor_normal.copy(), 'sensor_height': sensor_height,
                               'floor_prob': surface_net.last_floor.astype(np.float16) if getattr(surface_net, 'last_floor', None) is not None else np.zeros(1, np.float16)} if v2 else {}
            recorder(frame, model, data, head, noisy, rgb, rel, tracker.object_mask if obs.u is not None else None, row)
        log.write(json.dumps(row) + "\n")
        if writer:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.drawMarker(bgr, (WIDTH // 2, HEIGHT // 2), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            if obs.u is not None and tracker.object_mask is not None:
                contours, _ = cv2.findContours(tracker.object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                tint = bgr.copy()
                tint[tracker.object_mask > 0] = (0, 255, 0)
                bgr = cv2.addWeighted(tint, 0.3, bgr, 0.7, 0)
                cv2.drawContours(bgr, contours, -1, (0, 255, 0), 1)
            lines = [f"{obs.state} t={t:.1f}s gaze_err={off_axis:.1f}deg"]
            if velocity is not None:
                lines.append(f"speed {np.linalg.norm(velocity):.2f} true {row['true_speed']:.2f} m/s")
            for i, line in enumerate(lines):
                cv2.putText(bgr, line, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            for _ in range(max(1, round(VIDEO_FPS / fps))):
                writer.write(bgr)
        for i in range(substeps):
            head.servo_tick()
            mujoco.mj_kinematics(model, data)
            sensors.tick(t + (i + 1) * dt / substeps)
    log.close()
    if writer:
        writer.release()
    return summarise(name, fps, rows) | {"drops": tracker.drops, "verdicts": verdicts}


def summarise(name: str, fps: float, rows: list[dict]) -> dict:
    tracked = [r for r in rows if r["u"] is not None and r["state"] == "track"]
    first = next((r["t"] for r in rows if r["state"] == "track"), None)
    after = [r for r in rows if first is not None and r["t"] >= first]
    locked = [r for r in tracked if r["bearing_err_deg"] < 3.0]
    speeds = [r for r in tracked if r["est_speed"] is not None][int(fps) :]
    position = [np.linalg.norm(np.subtract(r["est_pos"], r["true_pos"])) for r in speeds]
    wrong = [r for r in tracked if r["bearing_err_deg"] > 5.0]
    starts = [b for a, b in zip(rows, rows[1:]) if a["state"] == "acquire" and b["state"] == "track"]
    return {
        "scenario": name,
        "lock_starts": len(starts),
        "not_object_frames": sum(1 for r in rows if r["mask_extra"] is not None and r["mask_extra"] > 0.35),
        # Looking the right way AND outlining the right thing, out of every frame.
        "well_outlined_pct": round(
            100 * sum(1 for r in rows if r["mask_extra"] is not None and r["mask_extra"] <= 0.25 and r["mask_cover"] >= 0.6) / max(1, len(rows)), 1
        ),
        "wrong_lock_starts": sum(1 for r in starts if r["bearing_err_deg"] > 5.0),
        "tracked_frames": len(tracked),
        "wrong_frames": len(wrong),
        "visible_pct": round(100 * sum(r["visible"] for r in rows) / len(rows), 1),
        "fps": fps,
        "acquired_s": first,
        # Of every frame, so time spent not having found it counts against the score.
        "locked_pct": round(100 * len(locked) / max(1, len(rows)), 1),
        "locked_visible_pct": round(100 * sum(r["visible"] for r in locked) / max(1, sum(r["visible"] for r in rows)), 1),
        "gaze_err_deg_median": round(float(np.median([r["gaze_err_deg"] for r in after])), 1) if after else None,
        "gaze_err_deg_p95": round(float(np.percentile([r["gaze_err_deg"] for r in after], 95)), 1) if after else None,
        "pos_err_m_median": round(float(np.median(position)), 3) if position else None,
        "speed_err_ms_median": round(float(np.median([abs(r["est_speed"] - r["true_speed"]) for r in speeds])), 3)
        if speeds
        else None,
        "true_speed_mean": round(float(np.mean([r["true_speed"] for r in rows[1:]])), 2),
        "tracker_ms_median": round(float(np.median([r["tracker_ms"] for r in rows])), 1),
        "drops_to_acquire": sum(1 for a, b in zip(after, after[1:]) if a["state"] == "track" and b["state"] == "acquire"),
    }


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--scene", action="store_true", help="objects from the surface network, then motion")
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--no-nano", action="store_true")
    ap.add_argument("--no-motion-cut", action="store_true")
    ap.add_argument("--layer", default="veto", choices=["off", "veto", "blobs"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--v2", action="store_true", help="feature ego-motion, range checks, fixations")
    args = ap.parse_args()
    OUT = Path(args.out)
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    results = []
    for name in names:
        for seed in range(args.seed, args.seed + args.seeds):
            results.append(run(name, args.fps, seed, args.video, build_model(TARGET_RGBA.get(name, RED)), v2=args.v2, layer_mode=args.layer, motion_cut=not args.no_motion_cut, nano=not args.no_nano, net=not args.no_net, scene=args.scene) | {"seed": seed})
            print(json.dumps(results[-1]), flush=True)
    (OUT / f"summary_{args.fps:g}hz{'_v2' if args.v2 else ''}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
