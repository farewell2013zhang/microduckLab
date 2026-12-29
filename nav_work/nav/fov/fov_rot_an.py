"""fov_rot_an.py SEED: analyse fov_rot_sSEED.npz plus camera pitch per pair (from fov_rot's exec'd prelude rerun cheaply)"""
import sys, numpy as np, math
R = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/fov/fov_rot_s{sys.argv[1]}.npz')['R']
g = R[R[:, 4] > 0.1]
print('dv percentiles', np.percentile(g[:, 3], [5, 25, 50, 75, 95]).round(1))
print('dpitch percentiles', np.percentile(g[:, 1], [5, 25, 50, 75, 95]).round(2))
print('du/tan(dyaw) percentiles', np.percentile(g[:, 2] / np.tan(np.radians(g[:, 0])), [5, 25, 50, 75, 95]).round(1))
