"""t7q/common.py: design 055 T7q - frame source shared by the edge-motion tracker and its analysis.
frames(tag, f0, f1) yields per recorded twin frame what the robot has (same pose path as t7h/trk_h.py, MODE aligned):
  i, sim_t, rgb (640 tall x 360 wide), Rc (world-from-camera, cv2 axes), C (camera position, z = height over the floor),
  rel, stp (X_new = rel X_old + stp, sensors' camera step from the previous frame; identity / 0 at a recorder gap), gap,
  normal (floor normal in this camera, pointing down), height.
No truth is used here (truth only in score / analysis scripts)."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from load import load, robotd_at, RUNS
from cam import cam_pose, F as FPX, CX, CY

K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]])
P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])   # cv2 camera axes in cam.py's (forward, left, up)


def frames(tag, f0=0, f1=None):
    D = load(tag); R, F = D['R'], D['F']
    sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    n = len(F['path']); f1 = n if f1 is None else min(f1, n)
    pose_prev = None
    for i in range(f0, f1):
        hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
        C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True)
        Rc = Rwc @ P
        gap = pose_prev is None or F['sim_t'][i] - F['sim_t'][i - 1] > 0.2
        if gap:
            rel, stp = np.eye(3), np.zeros(3)
        else:
            R0, C0 = pose_prev
            rel = Rc.T @ R0; stp = Rc.T @ (C0 - C)
        normal = Rc.T @ np.array([0, 0, -1.0]); height = float(C[2])
        bgr = cv2.imread(F['path'][i])
        yield dict(i=i, sim_t=float(F['sim_t'][i]), bgr=bgr, Rc=Rc, C=C, rel=rel, stp=stp, gap=gap, normal=normal, height=height)
        pose_prev = (Rc, C)
