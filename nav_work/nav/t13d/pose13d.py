"""t13d/pose13d.py TAG...: camera pose per frame (Rc world-from-camera cv2 axes, C) as common.frames, without images -> out/pose_TAG.npz"""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
import common
from common import load, robotd_at, cam_pose, P
R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
common.RUNS = R9
for tag in sys.argv[1:]:
    D = load(tag, R9); R, F = D['R'], D['F']
    sy = json.load(open(f'{R9}/{tag}.sync.json'))
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    n = len(F['path']); Rs = np.zeros((n, 3, 3)); Cs = np.zeros((n, 3))
    for i in range(n):
        hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
        C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True)
        Rs[i] = Rwc @ P; Cs[i] = C
    np.savez(f'out/pose_{tag}.npz', Rc=Rs, C=Cs); print(tag, n)
