"""What the robot itself has, and nothing else: the detector's only door to a recorded run.

Inputs (whitelist):
  noisy     the camera images the tracker saw
  gyro      relative rotation frame to frame, from the gyro (noisy, as track_sim makes it)
  K         intrinsics (calibration)
  cam_pos, cam_mat  camera pose from the robot's own kinematic model applied to the head servo
            encoder readings. Encoder: Dynamixel XL330, 4096 steps per turn (datasheet), so the reading
            is the true angle rounded to 2*pi/4096 rad (0.088 deg). The trunk is posed (stage 1), its pose
            known to the robot from its own kinematics.
Anything else in the recording (true poses, segmentation, control renders, light settings) is truth
and only the evaluation may read it: asking Inputs for it raises.
"""

import sys
import zlib
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import heldout as H  # noqa: E402
import track_sim as T  # noqa: E402

ENCODER_STEP = 2 * np.pi / 4096  # rad, XL330 resolution
KIN_ROT_OFFSET, KIN_POS_OFFSET = 0.5, 0.005  # deg, m per axis: fixed per run (mounting, calibration)
KIN_ROT_JITTER, KIN_POS_JITTER = 0.1, 0.0002  # deg, m per axis per frame (backlash, play)


def kinematic_camera(world, head_readings):
    """Camera pose per frame from the robot model and the encoder readings (not from the scene)."""
    path, edit, kind, rgba, size, change = H.WORLDS[world]
    m = T.build_model(rgba, edit)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key('STAND').qpos
    mujoco.mj_forward(m, d)
    head = T.Head(m, d)  # applies the same camera mounting fix as the tracker
    pos, mat = [], []
    for q in head_readings:
        for a, v in zip(head.qadr, q):
            d.qpos[a] = v
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        pos.append(d.cam_xpos[head.cam].copy())
        mat.append(d.cam_xmat[head.cam].reshape(3, 3).copy())
    return np.array(pos), np.array(mat)


class Inputs:
    ALLOWED = ('noisy', 'gyro', 'K', 'cam_pos', 'cam_mat')

    def __init__(self, npz, world):
        self._noisy = npz['noisy']
        self._gyro = npz['gyro_rel']
        self._K = npz['K']
        readings = np.round(npz['head_q'] / ENCODER_STEP) * ENCODER_STEP  # what the encoders report
        self._pos, self._mat = kinematic_camera(world, readings)
        # The kinematic pose is not the camera's true pose on a robot. Declared error (to be measured on
        # the robot): a fixed offset per run - mounting and calibration, 0.5 deg per axis and 5 mm per
        # axis - plus a small independent jitter per frame - servo backlash and play, 0.1 deg per axis
        # (through the ~0.1 m head lever: 0.2 mm). The encoders read every frame, so the error between
        # frames is the jitter, not the offset.
        rng = np.random.default_rng(zlib.crc32(world.encode()))  # fixed per world (str hash is salted)
        def rot(w):
            th = np.linalg.norm(w)
            Kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(th, 1e-12)
            return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
        R_off = rot(rng.normal(0, np.radians(KIN_ROT_OFFSET), 3))
        p_off = rng.normal(0, KIN_POS_OFFSET, 3)
        for i in range(len(self._pos)):
            self._mat[i] = self._mat[i] @ R_off @ rot(rng.normal(0, np.radians(KIN_ROT_JITTER), 3))
            self._pos[i] = self._pos[i] + p_off + rng.normal(0, KIN_POS_JITTER, 3)

    def __getitem__(self, key):
        if key not in self.ALLOWED:
            raise KeyError(f'{key!r} is not something the robot has (truth is for evaluation only)')
        return {'noisy': self._noisy, 'gyro': self._gyro, 'K': self._K, 'cam_pos': self._pos, 'cam_mat': self._mat}[key]
