"""t53d/lite_truth54.py TAG: STILL/PEER truth19 is 'lite' (sim_t only). Build t34/truth/TAG.truth19.npz (real file replacing the symlink; t54rec original untouched)
with speed (0.2 s, as truth_17), still_s (time < 0.05 m/s), dist (mover to trunk, render44 pose spline, as the full truth19 uses camera; here trunk) from the mover log."""
import sys, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44'); import render44 as R
tag = sys.argv[1]; src = f'{N}/t54rec/truth/{tag}.truth19.npz'; dst = f'{N}/t34/truth/{tag}.truth19.npz'
t = np.load(src)['sim_t']; mt, mx, my, myaw = R.mover_track(tag); st, a, b, c = R.reads(tag)
X, Y = np.interp(t, mt, mx), np.interp(t, mt, my); sp = np.hypot(X - np.interp(t - 0.2, mt, mx), Y - np.interp(t - 0.2, mt, my)) / 0.2
still = np.zeros(len(t))
for i in range(1, len(t)): still[i] = 0.0 if sp[i] >= 0.05 else still[i - 1] + (t[i] - t[i - 1])
P = np.array([a(min(max(x + R.OFF_DEF, st[0]), st[-1]))[:2] for x in t]); dist = np.hypot(X - P[:, 0], Y - P[:, 1])
if os.path.islink(dst): os.remove(dst)
np.savez(dst, sim_t=t, speed=sp, still_s=still, dist=dist, lite=np.array(1), derived=np.array(1))
print(tag, 'moving frames', int((sp >= 0.05).sum()), len(t))
