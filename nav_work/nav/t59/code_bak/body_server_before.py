"""A microduck body in MuJoCo, served to the real `robotd` over TCP.

    uv run duck-body                      # one duck, a viewer
    uv run duck-body --ducks 4            # four, sharing one world and one window
    uv run duck-body --port 7801
    uv run duck-body --headless           # no window, for tests and for many ducks

Then, on the daemon side:

    robotd --sim 127.0.0.1:7801

One duck per TCP port, from `--port` upwards, and one `mj_step` for all of them — so ducks share
a floor and can bump into each other, which is the difference between a room with four robots in
it and four robots on the same screen.

Everything above `duck_control::io::RobotIo` is the code that runs on a real robot — the 50 Hz loop,
the ONNX policies, safety, fall detection, odometry, kinematics, every IPC call. This process is the
only part that knows there is no robot.

**Why this repo.** It already owns the scenes, the BAM actuator models fitted to the real XL330s and
mjlab; serving a body to a daemon is the mirror of the sim2real it does today. The daemon-side half
lives in `microduck` because it implements an in-repo trait against an in-repo protocol.

## The protocol

Newline-delimited JSON over TCP, one request and one answer per line, `protocol` checked in the
handshake — the two halves live in two repositories, so "your simulator is old" and "your daemon is
old" must not be the same symptom. `duck_control::sim` is the other end and carries the reasoning
for TCP-not-a-unix-socket and JSON-not-a-packed-struct.

## Two mappings this side owns, on purpose

**Fifteen joints out here, fourteen in the model.** The daemon indexes joints as `JOINT_NAMES`,
which includes `mouth` at index 9; no alpha policy drives it and the walking model does not have it.
The daemon must not learn that, so this inserts and drops it. Where the knowledge about a model's
own shape lives is the whole reason the protocol carries the robot's units rather than MuJoCo's.

**Gravity, not just orientation.** The policy observes projected gravity in the trunk frame. MuJoCo
gives an orientation quaternion, so this does the rotation — the same arithmetic the IMU's SFLP
filter does on the robot, on the other side of the same wire.
"""
from __future__ import annotations

import argparse
import math
import os
import json
import socket
import socketserver
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.sim.camera import FPS as CAMERA_FPS
from mjlab_microduck.sim.camera import Camera, FrameHandler, FrameServer
from mjlab_microduck.sim.tof import COLS, ROWS, Tof

PROTOCOL = 1

# What the policies were trained at, and what `scripts/infer_policy.py` sets. The scenes ship 0.002;
# with that script's decimation of 4 this is exactly the 50 Hz the daemon's control loop runs at.
# Not a performance knob: the BAM actuator fit, the contact solref and the joint armature are all
# tuned at this step, so 0.002 gives a duck whose legs reach the right angles and still cannot hold
# itself up.
TIMESTEP = 0.005

# Where `scripts/infer_policy.py` puts a duck before it starts: trunk this high, upright, every joint
# at the home pose. Not a keyframe — the keyframes are poses and this is a *placement*.
HOME_TRUNK_Z = 0.125

# `duck_ipc_proto::JOINT_NAMES`, which is protocol: every positional array on the wire is indexed by
# it. Duplicated here rather than shared, because the two repositories cannot share a constant — and
# checked against the model at startup, which is the next best thing.
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
MOUTH_INDEX = JOINT_NAMES.index("mouth")

# `duck_control::DEFAULT_POSITION`, and `DEFAULT_POSE` in `infer_policy.py` with the mouth put back.
# The right leg is mirrored, not symmetric — worth reading rather than assuming.
HOME_POSE = (
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
)

SCENES = Path(__file__).resolve().parents[1] / "robot" / "microduck"
# `scene.xml`, not `scene_walk.xml`: the walking scene includes the model the RL work trains
# against, whose actuator default classes carry `contype="0" conaffinity="0"`, so the robot collides
# with nothing and sinks through a floor the scene really does contain.
DEFAULT_SCENE = SCENES / "scene.xml"
# The robot with no floor and no scenery — what extra ducks are attached from.
ROBOT_ONLY = SCENES / "robot_allcollisions.xml"

# Far enough apart not to touch at rest, close enough to be in one screenful.
SPACING = 0.5

# What the robot reports and nothing here simulates. Constants rather than omissions, so
# `robotctl health` shows a plausible robot instead of an alarming one.
NOMINAL_VOLTS = 7.4
NOMINAL_TEMP_C = 32.0


def duck_prefix(index: int) -> str:
    """`""` for the first duck — it is the scene's own — and `d1_`, `d2_` … for attached ones."""
    return "" if index == 0 else f"d{index}_"


def build_world(scene: Path, count: int) -> mujoco.MjModel:
    """One model holding `count` ducks, so they share a floor and can bump into each other.

    The scene already contains one duck; the rest are attached to it under a name prefix, which is
    what `MjSpec` is for. Sharing a world rather than running N simulators is the whole point: two
    ducks in separate physics can be beside each other on a screen and never touch, and "beside each
    other" is what every social behaviour is about.
    """
    mover = load_mover()
    if count == 1 and mover is None:
        return mujoco.MjModel.from_xml_path(str(scene))

    spec = mujoco.MjSpec.from_file(str(scene))
    if mover is not None:
        # DUCK_SIM_MOVER (evaluation only, design 055 T2): one scripted moving thing to follow. A mocap body,
        # so it moves exactly along its file and nothing can push it; contype/conaffinity 0, so it never
        # pushes a duck either (a pet steps aside). Ray casts (the ToF) and the cameras still see it.
        lx, ly, lz = mover["size"]
        body = spec.worldbody.add_body(name="mover", mocap=True, pos=[mover["x"][0], mover["y"][0], 0.0])
        # design 055 T7t: MOVER_TEX=path.png (env) or mover key "tex": an image texture on the box (texuniform,
        # MOVER_TEX_REP repeats per metre, default 2), like the training objects. Unset: the plain box as before.
        tex = os.environ.get("MOVER_TEX") or mover.get("tex")
        if tex:
            spec.add_texture(name="mover_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(tex))
            rep = float(os.environ.get("MOVER_TEX_REP", mover.get("tex_rep", 2.0)))
            mat = spec.add_material(name="mover_mat", texuniform=True, texrepeat=[rep, rep], specular=0.15, shininess=0.3)
            mat.textures = ["", "mover_tex"] + [""] * 8
            body.add_geom(name="mover_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx / 2, ly / 2, lz / 2],
                          pos=[0.0, 0.0, lz / 2], contype=0, conaffinity=0, material="mover_mat", rgba=[1.0, 1.0, 1.0, 1.0])
        else:
            body.add_geom(name="mover_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx / 2, ly / 2, lz / 2],
                          pos=[0.0, 0.0, lz / 2], contype=0, conaffinity=0, rgba=mover.get("rgba", [0.85, 0.45, 0.15, 1.0]))
        # design 055 T13c (training recordings only; key absent = unchanged): "light" {"scale", "head", "ambient", "dir",
        # "tint"} scales / tints the scene lights and the headlight, "dir" turns the directional light
        lt = mover.get("light")
        if lt:
            tint = np.asarray(lt.get("tint", [1.0, 1.0, 1.0]), dtype=float)
            for light in spec.lights:
                light.diffuse = np.asarray(light.diffuse, dtype=float) * float(lt.get("scale", 1.0)) * tint
                if "dir" in lt:
                    light.dir = np.asarray(lt["dir"], dtype=float)
            hl = spec.visual.headlight
            hl.diffuse = np.asarray(hl.diffuse, dtype=float) * float(lt.get("head", 1.0)) * tint
            hl.ambient = np.asarray(hl.ambient, dtype=float) * float(lt.get("ambient", 1.0)) * tint
    for index in range(1, count):
        # A fresh child every time: `attach` renames the spec it is given, so reusing one gives the
        # third duck names like `d2_d1_left_hip_yaw` and a compile error about incompatible ids.
        robot = mujoco.MjSpec.from_file(str(ROBOT_ONLY))
        frame = spec.worldbody.add_frame(pos=[0.0, index * SPACING, 0.0])
        spec.attach(robot, prefix=duck_prefix(index), frame=frame)
    return spec.compile()


def load_mover() -> dict | None:
    """DUCK_SIM_MOVER=path.json: {"size": [lx, ly, lz], "t": [...], "x": [...], "y": [...]} in world metres
    and simulation seconds (data.time). Unset: no mover, the world is exactly as before."""
    path = os.environ.get("DUCK_SIM_MOVER")
    if not path:
        return None
    with open(path) as f:
        mover = json.load(f)
    for key in ("t", "x", "y"):
        mover[key] = np.asarray(mover[key], dtype=float)
    # design 055 T4 (optional keys; absent = T2/T3 behaviour): "grid" = the walkable floor {res, x0, y0, w, h,
    # walk: "0101..." row-major}, needed by "detour" (give way by walking round the duck instead of waiting 4 s and
    # passing through it) and by "leash" (metres: legs are planned live, each goal 1-6 m from the mover and within
    # leash m of the duck; "t"/"x"/"y" then only give the start and the boot wait)
    g = mover.get("grid")
    if g is not None:
        g["walk"] = np.frombuffer(g["walk"].encode(), dtype=np.uint8).reshape(g["h"], g["w"]) == ord("1")
    return mover


def pose_table(scene: Path, keyframe: str) -> tuple[dict[str, float] | None, float]:
    """A named pose from the scene's keyframes, as joint name → angle.

    Read from a single-duck model and applied by name, because attaching a robot does not bring the
    scene's keyframes with it — and a pose is a fact about the robot, not about how many of them are
    in the room.
    """
    if keyframe.upper() == "HOME":
        return None, HOME_TRUNK_Z
    model = mujoco.MjModel.from_xml_path(str(scene))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) for i in range(model.nkey)]
    if keyframe not in names:
        raise SystemExit(
            f"no keyframe {keyframe!r} in {scene.name}. It has: {', '.join(n for n in names if n)}"
        )
    qpos = model.key_qpos[names.index(keyframe)]
    table = {}
    for joint in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if name in JOINT_NAMES:
            table[name] = float(qpos[model.jnt_qposadr[joint]])
    # The keyframe's own trunk height, not the home one: a seated duck placed at standing height is
    # a duck hovering above the floor, which drops the moment anybody enables it.
    return table, float(qpos[2])


def gravity_in_trunk(quat: np.ndarray) -> np.ndarray:
    """World gravity in the trunk frame. Upright is `[0, 0, -1]`.

    What the policy actually observes, and it is here rather than in the daemon because the daemon's
    IMU delivers exactly this, already rotated, from the sensor's own filter.
    """
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return -rotation.reshape(3, 3).T[:, 2]


class World:
    """The physics, shared by every duck in it.

    One `mj_step` advances all of them, which is what makes a shove real rather than decorative. The
    lock is held only to copy numbers in or out, never across a step: a daemon asking for sensors
    must not wait on the solver, for the same reason a real bus read does not wait on a servo.
    """

    def __init__(self, scene: Path, count: int = 1):
        self.model = build_world(scene, count)
        self.model.opt.timestep = TIMESTEP
        self.data = mujoco.MjData(self.model)
        self.lock = threading.Lock()
        self.bodies: list[Body] = []
        self.mover = load_mover()
        self.mover_yaw = 0.0
        self.mover_delay = 0.0
        self.mover_wait = 0.0
        # T4: detour state (angle round the duck), leash legs, event counts reported by movables()
        self.mover_detour: float | None = None
        self.mover_pos = None if self.mover is None else [float(self.mover["x"][0]), float(self.mover["y"][0])]
        self.mover_counts = [0, 0, 0]  # give-way waits started, detours, pass-throughs
        self.mover_mode = 0  # 0 walk, 1 wait, 2 detour, 3 pass through
        self.mover_nodetour = False  # a detour hit unwalkable floor in this give-way: wait to 4 s, then pass through
        self.leash_leg: tuple | None = None  # (t array, x array, y array) in mover clock
        self.leash_next: tuple | None = None
        self.leash_busy = False
        self.leash_rng = np.random.default_rng(int(self.mover.get("seed", 0)) + 7) if self.mover is not None else None
        # design 055 T39 (user: the mover must not snap): the box is a body that follows its path point ("carrot") like a
        # pet / small robot: yaw turns at most MOVER_YAW_RATE deg/s (default 150, mover key "yaw_rate"), it walks forward
        # along its yaw (turns in place when the carrot is far to the side), leash legs are smoothed (line-of-sight shortcut
        # + rounded corners + turn/accel-limited speed). MOVER_SMOOTH=0 restores the old instant-yaw staircase mover.
        self.mover_smooth = os.environ.get("MOVER_SMOOTH", "1") != "0"
        self.mover_wmax = math.radians(float(os.environ.get("MOVER_YAW_RATE", (self.mover or {}).get("yaw_rate", 150.0))))
        self.mover_target = None  # last carrot (x, y)
        # T39: MOVER_LOG=path -> "sim_t x y yaw mode" every 20 ms of sim time (the box's real pose, for truth)
        self.mover_log = open(os.environ["MOVER_LOG"], "a", buffering=1) if os.environ.get("MOVER_LOG") and self.mover is not None else None
        self.mover_log_n = 0
        self.mover_look = None  # path point >= 0.15 m ahead (x, y): the body steers towards it (turns before a leg starts)

    def movables(self) -> dict:
        """Where the loose objects of the room are now (geoms named obj_* / ball_*), as {name: [x, y]}.

        **Not part of the protocol and never seen by a robot.** For scoring a run only: it lets an
        evaluator tell a pushed ball from a map error. Read-only; changes nothing in the simulation.
        """
        with self.lock:
            out = {}
            for g in range(self.model.ngeom):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if name.startswith(("obj_", "ball_", "mover_")):
                    out[name] = [float(v) for v in self.data.geom_xpos[g][:2]]
            if self.mover is not None and ("grid" in self.mover or "leash" in self.mover):
                # T4 evaluation only: [mode, waits, detours, pass-throughs] (mode 0 walk 1 wait 2 detour 3 through)
                out["mover_state"] = [self.mover_mode, *self.mover_counts]
            if self.mover is not None:
                out["mover_yaw"] = float(self.mover_yaw)  # T39: the box's real yaw (rad, world), for truth
            return out

    # ---- design 055 T4 mover helpers (evaluation scene only) ----
    def _walkable(self, x: float, y: float) -> bool:
        g = self.mover.get("grid")
        if g is None:
            return True
        i, j = int((x - g["x0"]) / g["res"]), int((y - g["y0"]) / g["res"])
        return 0 <= i < g["w"] and 0 <= j < g["h"] and bool(g["walk"][j, i])

    def _route(self, a, b):
        """8-connected Dijkstra on the walkable grid (None if unreachable)."""
        import heapq
        g = self.mover["grid"]
        W, res, x0, y0 = g["walk"], g["res"], g["x0"], g["y0"]
        ca = (int((a[1] - y0) / res), int((a[0] - x0) / res))
        cb = (int((b[1] - y0) / res), int((b[0] - x0) / res))
        h, w = W.shape
        if not (0 <= ca[0] < h and 0 <= ca[1] < w and 0 <= cb[0] < h and 0 <= cb[1] < w) or not W[cb]:
            return None
        dist = {ca: 0.0}
        prev = {}
        q = [(0.0, ca)]
        while q:
            d, c = heapq.heappop(q)
            if c == cb:
                break
            if d > dist.get(c, 1e9) or d > 12.0 / res:
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == dj == 0:
                        continue
                    n = (c[0] + di, c[1] + dj)
                    if 0 <= n[0] < h and 0 <= n[1] < w and W[n]:
                        nd = d + (1.4142 if di and dj else 1.0)
                        if nd < dist.get(n, 1e9):
                            dist[n] = nd
                            prev[n] = c
                            heapq.heappush(q, (nd, n))
        if cb not in dist:
            return None
        p = [cb]
        while p[-1] != ca:
            p.append(prev[p[-1]])
        return [(x0 + (c[1] + 0.5) * res, y0 + (c[0] + 0.5) * res) for c in p[::-1]]

    def _los(self, a, b) -> bool:
        """T39: straight segment a-b stays on walkable cells (sampled every half cell)."""
        g = self.mover["grid"]
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (0.5 * g["res"])))
        return all(self._walkable(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1))

    def _smooth_leg(self, pa, t0: float, v: float, yaw0: float):
        """T39: grid route -> (t, x, y) a pet could walk: line-of-sight shortcut over walkable cells, corners rounded
        (quadratic arcs, radius <= 0.5 m, shrunk until walkable), speed <= v, <= 0.85 * yaw rate / curvature,
        accel <= 1.5 m/s^2 from rest to rest, and first a turn in place from yaw0 to the first direction."""
        pts = [pa[0]]
        i = 0
        while i < len(pa) - 1:
            k = i + 1
            while k + 1 < len(pa) and self._los(pa[i], pa[k + 1]):
                k += 1
            pts.append(pa[k])
            i = k
        P = np.asarray(pts, dtype=float)
        dense = [P[0]]
        for j in range(1, len(P)):
            B = P[j]
            if j == len(P) - 1:
                tail = B
                arc = []
            else:
                A, C = P[j - 1], P[j + 1]
                lab, lbc = np.linalg.norm(A - B), np.linalg.norm(C - B)
                r = min(0.5, 0.45 * lab, 0.45 * lbc)
                arc = []
                while r > 0.02:
                    p1, p2 = B + r * (A - B) / lab, B + r * (C - B) / lbc
                    arc = [(1 - u) ** 2 * p1 + 2 * (1 - u) * u * B + u * u * p2 for u in np.linspace(0, 1, 9)]
                    if all(self._walkable(q[0], q[1]) for q in arc):
                        break
                    r *= 0.5
                    arc = []
                tail = arc[0] if arc else B
            # straight part from the last dense point to tail, every <= 5 cm
            p0 = dense[-1]
            n = max(1, int(np.linalg.norm(tail - p0) / 0.05))
            dense += [p0 + (tail - p0) * k / n for k in range(1, n + 1)]
            dense += arc[1:]
        D = np.asarray(dense)
        seg = np.diff(D, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        keep = np.r_[True, ln > 1e-6]
        D = D[keep]
        seg = np.diff(D, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        if len(ln) == 0:
            return [t0], [float(D[0][0])], [float(D[0][1])]
        hd = np.arctan2(seg[:, 1], seg[:, 0])
        # speed limit at each dense point from the heading change around it
        vl = np.full(len(D), v)
        dths = np.zeros(len(D))
        for k in range(1, len(D) - 1):
            dth = dths[k] = abs((hd[k] - hd[k - 1] + math.pi) % (2 * math.pi) - math.pi)
            kap = dth / max(0.5 * (ln[k] + ln[k - 1]), 1e-6)
            if kap > 1e-6:
                vl[k] = min(v, 0.85 * self.mover_wmax / kap)
        vl[0] = vl[-1] = 0.0
        amax = 1.5
        for k in range(1, len(D)):
            vl[k] = min(vl[k], math.sqrt(vl[k - 1] ** 2 + 2 * amax * ln[k - 1]))
        for k in range(len(D) - 2, -1, -1):
            vl[k] = min(vl[k], math.sqrt(vl[k + 1] ** 2 + 2 * amax * ln[k]))
        turn = abs((hd[0] - yaw0 + math.pi) % (2 * math.pi) - math.pi) / self.mover_wmax
        ts, xs, ys = [t0], [float(D[0][0])], [float(D[0][1])]
        t = t0 + turn
        if turn > 0:
            ts.append(t); xs.append(xs[0]); ys.append(ys[0])
        for k in range(1, len(D)):
            # the path direction never turns faster than 0.85 x the body's yaw rate (sharp corner = turn on the spot)
            t += max(ln[k - 1] / max(0.5 * (vl[k] + vl[k - 1]), 0.05), dths[k - 1] / (0.85 * self.mover_wmax))
            ts.append(t); xs.append(float(D[k][0])); ys.append(float(D[k][1]))
        return ts, xs, ys

    def _follow(self, x: float, y: float, look=None) -> None:
        """T39: move the box body one step towards the carrot (x, y): yaw rate-limited, forward along its yaw only,
        <= 1.5 m/s (see the comment below)."""
        dt = self.model.opt.timestep
        self.mover_target = (x, y)
        old = self.data.mocap_pos[0]
        if not self.mover_smooth or self.data.time <= 0.5:
            sx, sy = x - old[0], y - old[1]
            if sx * sx + sy * sy > 1e-10:
                self.mover_yaw = math.atan2(sy, sx)
            nx, ny = x, y
        else:
            # unicycle: speed = 10/s x distance along the yaw (lag 0.12 m at 1.2 m/s), <= 1.5 m/s, none while the
            # carrot is > 75 deg off the nose (turn in place); yaw only steers while the carrot is > 5 mm away
            sx, sy = x - old[0], y - old[1]
            d = math.hypot(sx, sy)
            nx, ny = old[0], old[1]
            lk = look if look is not None else (x, y)
            lx, ly = lk[0] - old[0], lk[1] - old[1]
            if math.hypot(lx, ly) > 0.005:
                e = (math.atan2(ly, lx) - self.mover_yaw + math.pi) % (2 * math.pi) - math.pi
                w = self.mover_wmax * dt
                self.mover_yaw = (self.mover_yaw + max(-w, min(w, e)) + math.pi) % (2 * math.pi) - math.pi
            if d > 1e-6:
                e2 = (math.atan2(sy, sx) - self.mover_yaw + math.pi) % (2 * math.pi) - math.pi
                # pure-pursuit bound: slow enough that the arc through the carrot (radius d / (2 sin e)) is
                # within the yaw rate - else it would circle round a carrot that sits beside it
                vmax = min(1.5, 0.9 * self.mover_wmax * d / max(2.0 * abs(math.sin(e2)), 1e-6))
                step = 0.0 if abs(e2) > math.radians(75) else min(10.0 * dt * d * math.cos(e2), vmax * dt)
                nx, ny = old[0] + step * math.cos(self.mover_yaw), old[1] + step * math.sin(self.mover_yaw)
        self.mover_pos = [float(nx), float(ny)]
        self.data.mocap_pos[0] = [nx, ny, 0.0]
        self.data.mocap_quat[0] = [math.cos(self.mover_yaw / 2), 0.0, 0.0, math.sin(self.mover_yaw / 2)]

    def _hold(self) -> None:
        """T39: the carrot waits (give-way): the body still settles onto the last carrot (smooth mode only)."""
        if self.mover_smooth and self.mover_target is not None:
            self._follow(*self.mover_target)

    def _plan_leash(self, t0: float, pos, robot) -> None:
        """Background thread: the next leg from pos at mover clock t0 (a goal 1-6 m away within leash m of the duck,
        0.3-1.2 m/s, then a 2-15 s stop at half of them), as the T2 script but live."""
        rng, g, leash = self.leash_rng, self.mover["grid"], float(self.mover["leash"])
        wi = np.argwhere(g["walk"])
        leg = None
        for _ in range(300):
            c = wi[rng.integers(len(wi))]
            goal = (g["x0"] + (c[1] + 0.5) * g["res"], g["y0"] + (c[0] + 0.5) * g["res"])
            if 1.0 < math.hypot(goal[0] - pos[0], goal[1] - pos[1]) < 6.0 and math.hypot(goal[0] - robot[0], goal[1] - robot[1]) < leash:
                pa = self._route(pos, goal)
                if pa and len(pa) > 1:
                    v = rng.uniform(*self.mover.get("v_range", (0.3, 1.2)))
                    if self.mover_smooth:
                        ts, xs, ys = self._smooth_leg([tuple(pos)] + list(pa[1:]), t0, v, float(self.mover_yaw))
                        t = ts[-1]
                    else:
                        ts, xs, ys, t = [t0], [pos[0]], [pos[1]], t0
                        for a, b in zip(pa[:-1], pa[1:]):
                            t += math.hypot(b[0] - a[0], b[1] - a[1]) / v
                            ts.append(t); xs.append(b[0]); ys.append(b[1])
                    if rng.random() < float(self.mover.get("stop_p", 0.5)):
                        t += rng.uniform(*self.mover.get("stop_s", (2, 15)))
                        ts.append(t); xs.append(pa[-1][0]); ys.append(pa[-1][1])
                    leg = (np.array(ts), np.array(xs), np.array(ys))
                    break
        if leg is None:  # nothing found: stand 2 s and try again
            leg = (np.array([t0, t0 + 2.0]), np.array([pos[0], pos[0]]), np.array([pos[1], pos[1]]))
        self.leash_next = leg
        self.leash_busy = False

    @staticmethod
    def _ahead(ts, xs, ys, t: float):
        """T39: the first path point after time t that is >= 0.15 m from the path point at t (the way the body will go
        next, also while it still stands: it turns before it walks); the path end if none."""
        x0, y0 = float(np.interp(t, ts, xs)), float(np.interp(t, ts, ys))
        j = int(np.searchsorted(ts, t))
        for k in range(j, min(len(ts), j + 400)):
            if math.hypot(xs[k] - x0, ys[k] - y0) >= 0.15:
                return float(xs[k]), float(ys[k])
        return float(xs[-1]), float(ys[-1])

    def _scripted(self, t: float):
        m = self.mover
        if "leash" not in m or t <= m["t"][-1]:
            self.mover_look = self._ahead(m["t"], m["x"], m["y"], t)
            return float(np.interp(t, m["t"], m["x"])), float(np.interp(t, m["t"], m["y"]))
        leg = self.leash_leg
        if leg is None or t > leg[0][-1]:
            if self.leash_next is not None:
                nl = self.leash_next
                self.leash_next = None
                # planned from where the mover stood when asked; starts now (planning takes a few steps)
                shift = max(0.0, t - nl[0][0])
                self.leash_leg = leg = (nl[0] + shift, nl[1], nl[2])
            elif not self.leash_busy:
                self.leash_busy = True
                pos = self.mover_pos if leg is None else (float(leg[1][-1]), float(leg[2][-1]))
                q = self.data.qpos[self.bodies[0].trunk:self.bodies[0].trunk + 2] if self.bodies else (0.0, 0.0)
                threading.Thread(target=self._plan_leash, args=(t, tuple(pos), (float(q[0]), float(q[1]))), daemon=True).start()
        if leg is None:
            self.mover_look = None
            return tuple(self.mover_pos)
        self.mover_look = self._ahead(leg[0], leg[1], leg[2], t)
        return float(np.interp(t, leg[0], leg[1])), float(np.interp(t, leg[0], leg[2]))

    def place_mover(self) -> None:
        """Put the mover where its file says for data.time minus the time it spent giving way (linear in between,
        held after the end), facing the way it walks."""
        m = self.mover
        old = self.data.mocap_pos[0]
        t = self.data.time - self.mover_delay
        if "grid" in m or "leash" in m:
            return self._place_mover_t4(t, old)
        x, y = float(np.interp(t, m["t"], m["x"])), float(np.interp(t, m["t"], m["y"]))
        self.mover_look = self._ahead(m["t"], m["x"], m["y"], t)
        # it gives way like a pet: a step that would bring it within 0.45 m of a duck AND closer to it is not taken;
        # its clock waits (the whole remaining route is delayed), design 055 T2 (it walked through the robot)
        # (design 055 T3) after waiting 4 s in a row it walks on through (contype 0: no contact) - a pet would go
        # round a robot standing in its way; before, a robot standing still in its path froze it for good
        for body in self.bodies:
            q = self.data.qpos[body.trunk:body.trunk + 2]
            d_new = math.hypot(x - q[0], y - q[1])
            if d_new < 0.45 and d_new < math.hypot(old[0] - q[0], old[1] - q[1]) - 1e-6 and self.mover_wait < 4.0:
                self.mover_delay += self.model.opt.timestep
                self.mover_wait += self.model.opt.timestep
                self._hold()
                return
        if all(math.hypot(x - self.data.qpos[b.trunk], y - self.data.qpos[b.trunk + 1]) >= 0.45 for b in self.bodies):
            self.mover_wait = 0.0
        self._follow(x, y, self.mover_look)

    def _place_mover_t4(self, t: float, old) -> None:
        """T4 mover: scripted or leashed path; gives way like a pet: within 0.45 m of a duck and closing it waits,
        after 1.5 s of waiting it walks round the duck (0.55 m away, <= 2.5 rad/s round it, on walkable floor) while
        its clock runs; only if that is impossible (no walkable floor round the duck) it passes through after 4 s."""
        dt = self.model.opt.timestep
        x, y = self._scripted(t)
        q = self.data.qpos[self.bodies[0].trunk:self.bodies[0].trunk + 2] if self.bodies else None
        detour_on = "grid" in self.mover and self.mover.get("detour", True)
        if q is not None:
            qx, qy = float(q[0]), float(q[1])
            d_new = math.hypot(x - qx, y - qy)
            d_old = math.hypot(old[0] - qx, old[1] - qy)
            if self.mover_detour is None and self.mover_mode != 3:
                if d_new < 0.45 and d_new < d_old - 1e-6:
                    if self.mover_mode != 1:
                        self.mover_counts[0] += 1
                    self.mover_mode = 1
                    if self.mover_wait < 1.5 or not detour_on or self.mover_nodetour:
                        if self.mover_wait < 4.0:
                            self.mover_delay += dt
                            self.mover_wait += dt
                            self._hold()
                            return
                        self.mover_mode = 3
                        self.mover_counts[2] += 1
                    else:
                        self.mover_detour = math.atan2(old[1] - qy, old[0] - qx)
                        self.mover_mode = 2
                        self.mover_counts[1] += 1
                else:
                    self.mover_mode = 0
                    self.mover_wait = 0.0
                    self.mover_nodetour = False
            if self.mover_detour is not None:
                want = math.atan2(y - qy, x - qx)
                e = (want - self.mover_detour + math.pi) % (2 * math.pi) - math.pi
                if abs(e) < 0.05 and d_new >= 0.55:
                    self.mover_detour = None
                    self.mover_mode = 0
                    self.mover_wait = 0.0
                else:
                    # T5 review: "detour_rate" (rad/s round the duck) in the mover file; default 2.5 as T4
                    dr = float(self.mover.get("detour_rate", 2.5))
                    a = self.mover_detour + max(-dr * dt, min(dr * dt, e))
                    r = max(d_new, 0.55)
                    px, py = qx + r * math.cos(a), qy + r * math.sin(a)
                    if not self._walkable(px, py):
                        # cannot go round here: wait, then pass through as before (counted)
                        self.mover_detour = None
                        self.mover_mode = 1
                        self.mover_nodetour = True
                        self.mover_delay += dt
                        self._hold()
                        return
                    self.mover_detour = a
                    x, y = px, py
            elif self.mover_mode == 3 and d_new >= 0.45:
                self.mover_mode = 0
                self.mover_wait = 0.0
                self.mover_nodetour = False
        # no jumps: at most 1.5 m/s
        sx, sy = x - old[0], y - old[1]
        sl = math.hypot(sx, sy)
        if sl > 1.5 * dt and self.data.time > 0.5 and not self.mover_smooth:  # T39: the body follower caps speed
            x, y = old[0] + sx * 1.5 * dt / sl, old[1] + sy * 1.5 * dt / sl
        self._follow(x, y, None if self.mover_detour is not None else self.mover_look)

    def step(self, times: int = 1) -> None:
        """Advance the world, taking the lock once for the whole batch.

        **Batched because the lock is the bottleneck, not the solver.** Four daemons at 50 Hz make
        400 requests a second, each of which wants this lock, and Python hands the GIL around
        between every one of them — so a physics loop taking and releasing it 200 times a second
        loses. Four steps at 5 ms is 20 ms of world, which is exactly one control tick, so nothing
        sees a sensor older than the tick it belongs to.
        """
        with self.lock:
            for _ in range(times):
                if self.mover is not None:
                    self.place_mover()
                    if self.mover_log is not None:
                        self.mover_log_n += 1
                        if self.mover_log_n % 4 == 0:
                            p = self.data.mocap_pos[0]
                            self.mover_log.write(f"{self.data.time:.3f} {p[0]:.4f} {p[1]:.4f} {self.mover_yaw:.5f} {self.mover_mode}\n")
                mujoco.mj_step(self.model, self.data)
                # A duck nobody has enabled yet is put back where it was. Physics is shared, so
                # it cannot simply not be stepped — and a hand steadying one robot while another
                # walks about is an ordinary thing for a room to contain.
                for body in self.bodies:
                    if not body.released:
                        body.restore()


class Body:
    """One duck's view of the world: its joints, its actuators, its trunk."""

    def __init__(self, world: World, index: int, limp: bool = False, kp: float = 200.0):
        self.world = world
        self.index = index
        self.prefix = duck_prefix(index)
        model = world.model

        def ident(kind, name):
            found = mujoco.mj_name2id(model, kind, self.prefix + name)
            if found < 0:
                raise SystemExit(f"the model has no {name!r} for duck {index}")
            return found

        # By name, never by index: an MJCF edit reorders silently.
        self.actuators = []
        self.to_wire = []
        for wire_index, name in enumerate(JOINT_NAMES):
            found = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.prefix + name)
            if found >= 0:
                self.actuators.append(found)
                self.to_wire.append(wire_index)
        if not self.actuators:
            raise SystemExit(f"no actuated joints for duck {index} (prefix {self.prefix!r})")

        self.qpos_adr = np.array(
            [model.jnt_qposadr[model.actuator_trnid[a, 0]] for a in self.actuators]
        )
        self.qvel_adr = np.array(
            [model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in self.actuators]
        )
        # The depth sensor, on the model's own `tof` site — so a head that turns takes it along,
        # which is what makes `robot.look` a way to scan a room.
        self.tof = Tof(model, ident(mujoco.mjtObj.mjOBJ_SITE, "tof"), seed=index)
        # Built only when this duck is one of `--cameras`: a renderer costs 12 ms a frame, which is
        # forty times what stepping four ducks' physics costs.
        self.camera: Camera | None = None
        self.trunk = int(model.jnt_qposadr[ident(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")])
        self.trunk_dof = int(model.jnt_dofadr[ident(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")])

        self.actuator_slice = np.array(self.actuators)
        self._gain = model.actuator_gainprm[self.actuator_slice, 0].copy()

        # **Held until the daemon takes it.** A biped at a static pose is not stable: holding the
        # home pose with position control alone puts this duck on the ground in under a second, at
        # any timestep, from any placement — `infer_policy.py` never does it, because it has the
        # policy balancing from step zero. `robotd` deliberately does not enable torque when it
        # starts, so the seconds before it would be spent falling over.
        self.released = limp
        self.torque_on = not limp
        self.kp = kp
        self.held = None

    # ── placement ─────────────────────────────────────────────────────────

    def place(self, pose: dict[str, float] | None, trunk_z: float, offset_y: float) -> None:
        data = self.world.data
        # DUCK_SIM_START="x,y,yaw_deg": where the first duck starts (evaluation of exploration from different
        # places); unset = the origin facing +x, as always. Added on dev/local for design 054 step E.
        start = os.environ.get("DUCK_SIM_START") if self.index == 0 else None
        x, y, yaw = (0.0, offset_y, 0.0) if not start else [float(v) for v in start.split(",")]
        data.qpos[self.trunk + 0] = x
        data.qpos[self.trunk + 1] = y
        data.qpos[self.trunk + 2] = trunk_z
        half = math.radians(yaw) / 2.0
        data.qpos[self.trunk + 3 : self.trunk + 7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
        data.qvel[self.trunk_dof : self.trunk_dof + 6] = 0.0
        for slot, wire_index in enumerate(self.to_wire):
            name = JOINT_NAMES[wire_index]
            value = HOME_POSE[wire_index] if pose is None else pose.get(name, HOME_POSE[wire_index])
            data.qpos[self.qpos_adr[slot]] = value
            data.qvel[self.qvel_adr[slot]] = 0.0
        data.ctrl[self.actuator_slice] = data.qpos[self.qpos_adr]
        self._apply_torque()
        self.remember()

    def remember(self) -> None:
        data = self.world.data
        self.held = (
            data.qpos[self.trunk : self.trunk + 7].copy(),
            data.qpos[self.qpos_adr].copy(),
        )

    def restore(self) -> None:
        """Put this duck back where it was, for the one that has not been enabled yet."""
        if self.held is None:
            return
        trunk, joints = self.held
        data = self.world.data
        data.qpos[self.trunk : self.trunk + 7] = trunk
        data.qpos[self.qpos_adr] = joints
        data.qvel[self.trunk_dof : self.trunk_dof + 6] = 0.0
        data.qvel[self.qvel_adr] = 0.0

    # ── what the daemon sees ──────────────────────────────────────────────

    def sensors(self) -> dict:
        data = self.world.data
        with self.world.lock:
            sim_time = float(data.time)
            positions = data.qpos[self.qpos_adr].copy()
            velocities = data.qvel[self.qvel_adr].copy()
            force = data.actuator_force[self.actuator_slice].copy()
            quat = data.qpos[self.trunk + 3 : self.trunk + 7].copy()
            gyro = data.qvel[self.trunk_dof + 3 : self.trunk_dof + 6].copy()
            trunk = [float(v) for v in data.qpos[self.trunk : self.trunk + 3]]
            trunk_z = trunk[2]

        wire_pos = [0.0] * len(JOINT_NAMES)
        wire_vel = [0.0] * len(JOINT_NAMES)
        wire_cur = [0.0] * len(JOINT_NAMES)
        for slot, wire_index in enumerate(self.to_wire):
            wire_pos[wire_index] = float(positions[slot])
            wire_vel[wire_index] = float(velocities[slot])
            # Not calibrated against a real servo: a stand-in with the right shape, so a consumer
            # watching load sees load. Amps from a simulated torque would be a fiction with a unit.
            wire_cur[wire_index] = abs(float(force[slot])) * 100.0

        return {
            "positions": wire_pos,
            "velocities": wire_vel,
            "currents_ma": wire_cur,
            # **Not part of the protocol, and deliberately extra.** No robot can measure how high its
            # own trunk is, and serde ignores these on the daemon side. They are here because a tool
            # asking "did it stand up?" has no other way to know — a duck sitting on its bottom with
            # a vertical trunk has gravity [0, 0, -1] too — and because a simulator whose seconds are
            # not seconds ruins a policy silently.
            "trunk_z": trunk_z,
            # Where this duck is in the room. No robot knows that either — it is here so a simulated
            # radio can decide who is close enough to hear whom, which is the one thing a real BLE
            # advertisement gets for free and a faked one has to be told.
            "trunk": trunk,
            "sim_time": sim_time,
            "imu": {
                "gyro": [float(v) for v in gyro],
                "gravity": [float(v) for v in gravity_in_trunk(quat)],
                "quat": [float(v) for v in quat],
            },
        }

    def slow_sensors(self) -> dict:
        return {"volts": NOMINAL_VOLTS, "temps_c": [NOMINAL_TEMP_C] * len(JOINT_NAMES)}

    def depth(self) -> dict:
        """One 8x8 depth frame, in the units `tofd` publishes.

        Sixty-four ray casts, so this is the most expensive thing here — asked for at the sensor's
        own 15 Hz rather than the control loop's 50, exactly as the hardware is.
        """
        with self.world.lock:
            distance_mm, status = self.tof.frame(self.world.data)
        return {"rows": ROWS, "cols": COLS, "distance_mm": distance_mm, "status": status}

    # ── what the daemon commands ──────────────────────────────────────────

    def set_targets(self, wire_targets: list[float]) -> None:
        if len(wire_targets) != len(JOINT_NAMES):
            raise ValueError(f"expected {len(JOINT_NAMES)} targets, got {len(wire_targets)}")
        with self.world.lock:
            for slot, wire_index in enumerate(self.to_wire):
                self.world.data.ctrl[self.actuators[slot]] = wire_targets[wire_index]

    def set_gain(self, kp: int) -> None:
        with self.world.lock:
            self.kp = float(kp)
            self._apply_torque()

    def set_torque(self, on: bool) -> None:
        with self.world.lock:
            self.torque_on = bool(on)
            if on:
                self.released = True
                # Torque arriving must not fling the robot at a stale target.
                self.world.data.ctrl[self.actuator_slice] = self.world.data.qpos[self.qpos_adr]
            self._apply_torque()

    def _apply_torque(self) -> None:
        """Torque off means limp, not frozen.

        Refusing to command a fallen robot only freezes it in the pose it fell in — which is why
        `RobotIo::set_gain` exists at all. Zero gain is the simulated equivalent of cutting power.
        The daemon's kp is a Dynamixel register value whose 200 is what BAM fitted the model's own
        gain to, so it is a ratio against 200 rather than a number in the same units.
        """
        scale = (self.kp / 200.0) if self.torque_on else 0.0
        model = self.world.model
        model.actuator_gainprm[self.actuator_slice, 0] = self._gain * scale
        model.actuator_biasprm[self.actuator_slice, 1] = -self._gain * scale


class Handler(socketserver.StreamRequestHandler):
    """One duck's daemon. One connection at a time, which is the real relationship too."""

    def handle(self) -> None:
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        body: Body = self.server.body
        print(f"== duck {body.index}: daemon connected from {self.client_address}", flush=True)
        for raw in self.rfile:
            try:
                answer = self.dispatch(body, json.loads(raw))
            except Exception as error:  # a bad frame must not take the simulator down with it
                answer = {"error": str(error)}
            self.wfile.write((json.dumps(answer) + "\n").encode())
            self.wfile.flush()
        print(f"== duck {body.index}: daemon disconnected", flush=True)

    def dispatch(self, body: Body, request: dict) -> dict:
        op = request.get("op")
        if op == "hello":
            asked = request.get("protocol")
            if asked != PROTOCOL:
                raise ValueError(
                    f"the daemon speaks protocol {asked} and this simulator speaks {PROTOCOL}"
                )
            return {"protocol": PROTOCOL}
        if op == "read":
            return body.sensors()
        if op == "write":
            body.set_targets(request["targets"])
            return {}
        if op == "gain":
            body.set_gain(int(request["kp"]))
            return {}
        if op == "torque":
            body.set_torque(bool(request["on"]))
            return {}
        if op == "slow":
            return body.slow_sensors()
        if op == "tof":
            return body.depth()
        if op == "movables":  # evaluation only, see World.movables
            return body.world.movables()
        raise ValueError(f"unknown op {op!r}")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def run(world: World, headless: bool) -> None:
    """Step in real time.

    **Real time, not as fast as possible.** The daemon's loop is wall-clock and its health gate
    fails below 45 of 50 Hz, so a simulator running at its own pace does not merely look wrong — it
    makes every duck report unhealthy and the updater start rolling releases back.
    """
    viewer = None
    if not headless:
        try:
            import mujoco.viewer

            # No side panels: this window is for watching ducks, and everything the panels would
            # drive belongs to the daemons.
            viewer = mujoco.viewer.launch_passive(
                world.model, world.data, show_left_ui=False, show_right_ui=False
            )
        except Exception as error:
            print(f"== no viewer ({error}); running headless", flush=True)

    dt = world.model.opt.timestep
    # One control tick of world per pass: 20 ms, the same decimation `infer_policy.py` uses.
    batch = max(1, round(0.020 / dt))
    period = batch * dt
    # A frame every N passes, counted — not `data.time % 0.033`, which is float arithmetic on an
    # accumulating value and fires when it feels like it. 30 rather than 60: `viewer.sync()` copies
    # the scene on this thread, and with several ducks in it that is the difference between keeping
    # real time and not.
    passes_per_frame = max(1, round((1.0 / 30.0) / period))
    # The cameras, at their own rate — slower than the viewer and far slower than physics.
    eyes = [b for b in world.bodies if b.camera is not None]
    passes_per_eye = max(1, round((1.0 / CAMERA_FPS) / period))
    step = 0
    next_step = time.perf_counter()
    behind = 0
    try:
        while True:
            world.step(batch)
            if viewer is not None and not viewer.is_running():
                break
            next_step += period
            slack = next_step - time.perf_counter()
            # Only sleep when there is something worth sleeping for: `time.sleep` on a few
            # milliseconds overshoots by more than it waits.
            if slack > 0.002:
                time.sleep(slack)
            elif slack < -0.25:
                behind += 1
                print(
                    f"== behind real time by {-slack:.2f}s (x{behind}) — fewer ducks, or --headless",
                    flush=True,
                )
                next_step = time.perf_counter()
            step += 1
            if viewer is not None and step % passes_per_frame == 0:
                viewer.sync()
            if eyes and step % passes_per_eye == 0:
                for body in eyes:
                    if body.camera is not None:
                        body.camera.render(world)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--ducks", type=int, default=1, help="how many, sharing one world")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7801, help="the first duck's port; +1 each")
    parser.add_argument("--headless", action="store_true", help="no viewer window")
    parser.add_argument(
        "--cameras",
        default="",
        help="which ducks render a head camera, by letter — `a`, `a,c`, or `all`. Opt in, because a "
        "rendered frame costs 12 ms and four cameras is most of a core; four ducks without them is "
        "nothing. Each becomes a frame port at --frame-port + its index",
    )
    parser.add_argument("--frame-port", type=int, default=7901, help="the first camera's port")
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument(
        "--limp",
        action="store_true",
        help="start with no torque, so a duck collapses where it stands — a robot found on the "
        "floor, which is what `robotd`'s seated-boot path is for",
    )
    parser.add_argument(
        "--keyframe",
        default="SIT",
        help="where to start. SIT is a duck folded on the floor, which is stable while it waits and "
        "which the standing policy rises from on its own. HOME is infer_policy.py's placement — "
        "home pose, trunk 0.125 m, upright — and STAND and FOLD are the scene's other poses",
    )
    args = parser.parse_args()

    if not args.scene.exists():
        raise SystemExit(
            f"no scene at {args.scene}. Available:\n  "
            + "\n  ".join(sorted(p.name for p in SCENES.glob("scene*.xml")))
        )
    if args.ducks < 1:
        raise SystemExit("--ducks needs at least one duck")

    world = World(args.scene, args.ducks)
    pose, trunk_z = pose_table(args.scene, args.keyframe)
    wanted = set()
    if args.cameras.strip() == "all":
        wanted = set(range(args.ducks))
    elif args.cameras.strip():
        wanted = {ord(c.strip()) - ord("a") for c in args.cameras.split(",") if c.strip()}
    servers = []
    for index in range(args.ducks):
        body = Body(world, index, limp=args.limp)
        body.place(pose, trunk_z, offset_y=index * SPACING)
        world.bodies.append(body)
        # Kinematics before anything can be asked for. `site_xpos` and `site_xmat` are unpopulated
        # until a forward pass has run — zero, not stale — and a ToF read that arrives first casts a
        # zero-length ray, which MuJoCo answers by aborting the process. Building a renderer takes
        # long enough that `tofd` won every time once cameras were switched on.
        mujoco.mj_forward(world.model, world.data)
        server = Server((args.host, args.port + index), Handler)
        server.body = body
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)

        if index in wanted:
            body.camera = Camera(world.model, f"{body.prefix}head_camera")
            frames = FrameServer((args.host, args.frame_port + index), FrameHandler)
            frames.camera = body.camera
            frames.fps = args.camera_fps
            threading.Thread(target=frames.serve_forever, daemon=True).start()
            servers.append(frames)

    print(f"== {args.scene.name}: {args.ducks} duck(s), starting at {args.keyframe}", flush=True)
    for index in range(args.ducks):
        eye = f" · camera on {args.host}:{args.frame_port + index}" if index in wanted else ""
        print(f"==   duck {index}: robotd --sim {args.host}:{args.port + index}{eye}", flush=True)

    run(world, headless=args.headless)


if __name__ == "__main__":
    main()
