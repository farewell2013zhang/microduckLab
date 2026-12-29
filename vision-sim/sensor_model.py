"""036h: what the robot's own sensors say the camera did, built the way the real Microduck is built.

Hardware (repos/microduck: duck-control/src/imu.rs, bus.rs, README):
  - IMU: LSM6DSV16X on the imu_to_dxl board in the TRUNK, gyro +-500 dps at 17.5 mdps per count, chip
    estimates its own bias; read with the servos at 50 Hz.
  - Head joints: Dynamixel XL330, absolute encoder 4096 counts per turn (0.088 deg), read at 50 Hz.
  - The camera frame is not taken in step with those reads.

So the camera's rotation is the trunk's (gyro) composed with the head joints' change (encoders through
the robot's kinematic model); its translation comes from the same kinematics. In stage 1 the trunk is
posed: the gyro sees only its own error, and the head encoders carry nearly all of the camera motion.

Errors (declared; chip resolution and rates are from the hardware, the sizes marked GUESS are to be
measured on the robot - Allan variance of a still gyro, camera-IMU time offset from a checkerboard):
  encoder   rounding to 0.088 deg
  play      neck/head compliance and backlash after the encoder: a slowly wandering angle per joint,
            AR(1), GUESS 0.2 deg, 1 s
  timing    the reading is the joints' angle at t - delay, delay = the robot's fixed residual offset (GUESS 5 ms) + per frame
            jitter (GUESS 2 ms); the error grows with the head's speed
  mounting  camera on the head: fixed for the robot (GUESS 0.5 deg, 5 mm), cancels between frames, shifts the
            floor plane the robot believes in
  gyro      white noise density 2.8 mdps/sqrt(Hz) (LSM6DSV16X datasheet, to check), quantised to 17.5 mdps,
            residual bias per run GUESS 0.1 deg/s, scale error GUESS 1 %, sampled at 50 Hz and summed over
            the frame

The errors are correlated over time (offset, bias, play), not drawn afresh every frame as before.
`declared_cov` gives the per-frame covariance a consumer should assume, including the speed term.
"""

from __future__ import annotations

import mujoco
import numpy as np

ENCODER_STEP = 2 * np.pi / 4096
PLAY_SD = np.radians(0.2)  # GUESS
PLAY_TAU = 1.0  # s, GUESS
DELAY_OFFSET_SD = 0.005  # s, GUESS
DELAY_JITTER_SD = 0.002  # s, GUESS
MOUNT_ROT_SD, MOUNT_POS_SD = np.radians(0.5), 0.005  # GUESS
GYRO_DENSITY = np.radians(2.8e-3)  # rad/s/sqrt(Hz), datasheet (to check)
GYRO_LSB = np.radians(17.5e-3)  # rad/s per count
GYRO_BIAS_SD = np.radians(0.1)  # rad/s, GUESS (after the chip's own bias estimate)
GYRO_SCALE_SD = 0.01  # GUESS
IMU_HZ = 50.0
HEAD_LEVER = 0.1  # m, encoder axis to camera, roughly (for the declared translation error)
S = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes to cv2's
ROBOT_SEED = 36  # the one simulated robot's fixed errors (delay offset, mounting, gyro scale)


def rotvec(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


class RobotSensors:
    """Per frame: the camera's step (rotation, translation, cv2 axes, X_new = R X_old + t) and the floor
    plane, as the robot itself works them out. Truth (`data`) is read only to simulate the readings."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, head, rng: np.random.Generator, fps: float):
        self.m, self.truth, self.head, self.rng, self.dt = model, data, head, rng, 1.0 / fps
        self.kin = mujoco.MjData(model)  # the robot's own model, posed from its readings
        self.kin.qpos[:] = data.qpos
        mujoco.mj_forward(model, self.kin)
        # what belongs to THE robot (one robot; user, 2026-11-07): the same in every run and scene, drawn
        # once from a fixed robot seed; to be replaced by the values measured on the real robot
        unit = np.random.default_rng(ROBOT_SEED)
        self.delay = abs(unit.normal(0, DELAY_OFFSET_SD))
        self.R_mount = rotvec(unit.normal(0, MOUNT_ROT_SD, 3))
        self.p_mount = unit.normal(0, MOUNT_POS_SD, 3)
        self.scale = 1 + unit.normal(0, GYRO_SCALE_SD, 3)
        # what changes from one power-on to the next: the gyro's residual bias
        self.bias = rng.normal(0, GYRO_BIAS_SD, 3)
        self.play = np.zeros(len(head.qadr))
        self.history: list[tuple[float, np.ndarray]] = []  # (time, true head angles) at each servo tick
        self.prev_pose: tuple[np.ndarray, np.ndarray] | None = None
        self.prev_q: np.ndarray | None = None
        self.step_from: tuple | None = None
        self.speed = np.zeros(len(head.qadr))
        self.accel_step = np.zeros(len(head.qadr))  # change of joint speed since the previous frame
        self.trunk_rot_prev = data.xmat[1].reshape(3, 3).copy()
        self.trunk0 = self.trunk_rot_prev.copy()  # the trunk pose the kinematic model assumes
        self.trunk_est = self.trunk0.copy()

    def tick(self, t: float) -> None:
        """Call after every servo tick with the simulation time."""
        self.history.append((t, np.array([self.truth.qpos[a] for a in self.head.qadr])))
        self.history = self.history[-20:]

    def _angles_at(self, t: float) -> np.ndarray:
        ts = np.array([h[0] for h in self.history])
        qs = np.array([h[1] for h in self.history])
        if t <= ts[0]:
            return qs[0]
        return np.array([np.interp(t, ts, qs[:, j]) for j in range(qs.shape[1])])

    def _camera_pose(self, q: np.ndarray):
        for a, v in zip(self.head.qadr, q):
            self.kin.qpos[a] = v
        mujoco.mj_kinematics(self.m, self.kin)
        mujoco.mj_comPos(self.m, self.kin)
        mujoco.mj_camlight(self.m, self.kin)
        R = self.kin.cam_xmat[self.head.cam].reshape(3, 3) @ self.R_mount
        p = self.kin.cam_xpos[self.head.cam] + self.p_mount
        return R.copy(), p.copy()

    def read(self, t: float):
        """The camera step since the previous frame, and this frame's floor (unit normal pointing down,
        camera height), in cv2 camera axes."""
        rng = self.rng
        a = np.exp(-self.dt / PLAY_TAU)
        self.play = a * self.play + np.sqrt(1 - a * a) * rng.normal(0, PLAY_SD, self.play.shape)
        delay = self.delay + rng.normal(0, DELAY_JITTER_SD)
        q_true = self._angles_at(t - delay)
        q = np.round(q_true / ENCODER_STEP) * ENCODER_STEP + self.play
        R_cam, p_cam = self._camera_pose(q)
        # trunk gyro: true trunk rotation over the frame, plus its errors, summed over 50 Hz samples
        trunk = self.truth.xmat[1].reshape(3, 3).copy()
        w_true = np.zeros(3)
        rel_trunk = self.trunk_rot_prev.T @ trunk
        ang = np.arccos(np.clip((np.trace(rel_trunk) - 1) / 2, -1, 1))
        if ang > 1e-9:
            w_true = ang / (2 * np.sin(ang)) * np.array([rel_trunk[2, 1] - rel_trunk[1, 2], rel_trunk[0, 2] - rel_trunk[2, 0], rel_trunk[1, 0] - rel_trunk[0, 1]]) / self.dt
        self.trunk_rot_prev = trunk
        n = max(1, round(IMU_HZ * self.dt))
        samples = w_true * self.scale + self.bias + rng.normal(0, GYRO_DENSITY * np.sqrt(IMU_HZ / 2), (n, 3))
        samples = np.round(samples / GYRO_LSB) * GYRO_LSB
        trunk_step = rotvec(samples.mean(0) * self.dt)  # in the trunk's axes
        self.trunk_est = self.trunk_est @ trunk_step
        # the kinematic model poses the head on the trunk where it started; the gyro's integrated turn of
        # the trunk carries that to the world (stage 1: the trunk is posed, so this is the gyro's error)
        R_cam_world = self.trunk_est @ self.trunk0.T @ R_cam
        if self.prev_pose is None:
            rel, step = np.eye(3), np.zeros(3)
            self.speed[:] = 0
        else:
            R0, p0 = self.prev_pose
            rel = S @ R_cam_world.T @ R0 @ S
            step = S @ R_cam_world.T @ (p0 - p_cam)
            speed = (q - self.prev_q) / self.dt
            self.accel_step, self.speed = speed - self.speed, speed
        self.step_from = self.prev_pose  # the previous frame's pose: the step just read starts there
        self.prev_pose, self.prev_q = (R_cam_world, p_cam), q
        # the floor from the kinematic pose (the trunk's tilt is known drift-free from the chip's fused gravity)
        normal = S @ R_cam.T @ np.array([0.0, 0.0, -1.0])
        return rel, step, normal, float(p_cam[2])

    def declared_sd(self) -> tuple[float, float]:
        """Per-frame rotation (rad) and translation (m) error a consumer should assume, per axis: what
        the robot can know about its own readings (rounding, play, timing at the measured joint speed,
        gyro). The camera's errors per axis are taken as the joints' errors (head angles map nearly
        one to one onto camera angles)."""
        a = np.exp(-self.dt / PLAY_TAU)
        play_step2 = 2 * (1 - a) * PLAY_SD**2  # change of an AR(1) between frames
        enc2 = 2 * ENCODER_STEP**2 / 12
        # a reading late by delay d: the step between two frames is off by (d_now - d_before) * speed
        # (the jitter) plus d * (speed now - speed before) (the fixed part, through the speed's change)
        timing2 = 2 * DELAY_JITTER_SD**2 * float(np.max(self.speed**2)) + DELAY_OFFSET_SD**2 * float(np.max(self.accel_step**2))
        gyro2 = (GYRO_BIAS_SD * self.dt) ** 2 + GYRO_DENSITY**2 * self.dt
        rot = float(np.sqrt(enc2 + play_step2 + timing2 + gyro2))
        return rot, rot * HEAD_LEVER


def _log_rot(R: np.ndarray) -> np.ndarray:
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-12:
        return np.zeros(3)
    return ang / (2 * np.sin(ang)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def declared_cov(sensors: "RobotSensors") -> np.ndarray:
    """6x6 covariance of the step error (rotation as a left perturbation in cv2 camera axes, then
    translation, m), as the robot can work it out from its own readings: each joint's angle error this
    frame (rounding, play, timing jitter x speed, fixed delay x change of speed) carried to the camera
    through the kinematic model's Jacobian. Rotation and translation errors share their cause (a joint
    angle wrong by d moves the camera on its lever), so they come out correlated, not independent.
    Plus the trunk gyro's own error on the rotation and a floor on the translation (the model's
    lengths, 0.05 mm, GUESS)."""
    a = np.exp(-sensors.dt / PLAY_TAU)
    var_q = (2 * ENCODER_STEP**2 / 12 + 2 * (1 - a) * PLAY_SD**2
             + 2 * DELAY_JITTER_SD**2 * sensors.speed**2 + DELAY_OFFSET_SD**2 * sensors.accel_step**2)
    R0, p0 = sensors.step_from if sensors.step_from is not None else (None, None)
    q = sensors.prev_q  # this frame's angles (read() has just stored them)
    if R0 is None or q is None:
        rot, _ = sensors.declared_sd()
        return np.diag([rot**2] * 3 + [(rot * HEAD_LEVER) ** 2] * 3)
    # the step as a function of this frame's angles (the previous frame's error is the same kind and
    # already in var_q through the factor 2 of the frame-to-frame terms)
    Rc, pc = sensors._camera_pose(q)
    Rc = sensors.trunk_est @ sensors.trunk0.T @ Rc
    rel0, t0 = S @ Rc.T @ R0 @ S, S @ Rc.T @ (p0 - pc)
    J = np.zeros((6, len(q)))
    eps = 1e-4
    for j in range(len(q)):
        dq = q.copy()
        dq[j] += eps
        Rj, pj = sensors._camera_pose(dq)
        Rj = sensors.trunk_est @ sensors.trunk0.T @ Rj
        J[:3, j] = _log_rot((S @ Rj.T @ R0 @ S) @ rel0.T) / eps
        J[3:, j] = (S @ Rj.T @ (p0 - pj) - t0) / eps
    sensors._camera_pose(q)
    cov = J @ np.diag(var_q) @ J.T
    cov[:3, :3] += np.eye(3) * ((GYRO_BIAS_SD * sensors.dt) ** 2 + GYRO_DENSITY**2 * sensors.dt)
    cov[3:, 3:] += np.eye(3) * 0.00005**2
    return cov
