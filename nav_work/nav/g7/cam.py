"""cam.py: camera pose per frame from the logged head pose (twin LOG_TOF "head", adb81b1).
head.tof_pos / tof_quat: ToF site in the trunk frame (MuJoCo, quat w x y z); gravity: unit gravity in the trunk frame;
trunk_h: trunk origin height above the floor. Camera and ToF sit on the same head part (robot_groundcontact.xml):
  camera site in head: pos (0.0155, -9e-5, -0.0733) quat (0 0 -1 0)   (MuJoCo camera looks along -z, image up = +y)
  tof site in head:    pos (0.0135, 0.0224, -0.0733) quat (0.707 0 0.707 0)
cam_pose(head, x, y, yaw) -> (C world position (x, y, z above floor), Rwc world-from-camera rotation; world z up,
yaw = trunk heading). pix_dir(Rwc, u, v) -> world ray directions; project(C, Rwc, P) -> pixels."""
import math, numpy as np

import os
CAM_DL = float(os.environ.get('CAM_DL', '-0.022')); CAM_DH = float(os.environ.get('CAM_DH', '-0.018'))
F = 180 / math.tan(math.radians(22.5)); CX, CY = 179.5, 319.5  # upright image 360 wide x 640 tall; fovy 45 deg (MuJoCo default) on the 360 side


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


R_TOF_H = qmat((0.70710678, 0, 0.70710678, 0)); P_TOF_H = np.array([0.0135, 0.0224, -0.0733])
R_CAM_H = qmat((0, 0, -1, 0)); P_CAM_H = np.array([0.0155, -9e-5, -0.0733])


def level(grav):
    """rotation level-from-trunk: level z up (= -gravity), level x = trunk x projected on the level plane"""
    z = -np.asarray(grav, float); z /= np.linalg.norm(z)
    x = np.array([1.0, 0, 0]) - z[0] * z; x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def cam_pose(head, x, y, yaw, now=False):
    """camera = ToF sensor frame (x optical axis, y left, z up; tof_quat maps it into the trunk, as vnav tof.rs),
    at the ToF position (the 2.2 cm side offset ignored). Upright (portrait) image: right = -y, up = +z.
    Returns C (x, y, height) and Rwc whose columns are the camera's x (forward), y (left), z (up) in the world."""
    q = head['now_quat'] if now else head['tof_quat']
    gr = head['now_grav'] if now else head['gravity']
    th = head['now_h'] if now else head['trunk_h']
    L = level(gr); c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Rwc = Rz @ L @ qmat(q)
    pc = Rz @ L @ np.array(head['tof_pos'])
    C = np.array([x + pc[0], y + pc[1], th + pc[2]])
    # camera offset from the ToF found by floor-warp self-calibration (calib2.py, s8 truth poses, 2026-11-28):
    # 2.2 cm to the camera's right (= the head-frame y distance between the two sites) and 1.8 cm lower
    C = C + Rwc @ np.array([0.0, CAM_DL, 0.0]) + np.array([0.0, 0.0, CAM_DH])
    return C, Rwc


def pix_dir(Rwc, u, v):
    """upright image pixel (column u, row v) -> world ray direction"""
    d = np.stack([np.ones(np.shape(u)), -(np.asarray(u, float) - CX) / F, -(np.asarray(v, float) - CY) / F], -1)
    return d @ Rwc.T


def project(C, Rwc, P):
    """world points (n,3) -> upright pixels (n,2) (column, row), in front flag"""
    d = (np.asarray(P) - C) @ Rwc
    z = d[:, 0]
    u = CX - F * d[:, 1] / np.maximum(z, 1e-6); v = CY - F * d[:, 2] / np.maximum(z, 1e-6)
    return np.stack([u, v], 1), z > 0.02


def pitch_roll(Rwc):
    pitch = math.degrees(math.asin(np.clip(Rwc[2, 0], -1, 1)))
    roll = math.degrees(math.asin(np.clip(Rwc[2, 1], -1, 1)))
    return pitch, roll
