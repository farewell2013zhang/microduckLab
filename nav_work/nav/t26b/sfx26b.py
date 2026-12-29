"""t26b/sfx26.py DIR SUF [SUF...]: step error vs truth on fast (>= 2 deg/fr) frames, split exact-truth pairs (both frames' render time = a
body read, t19/res/fkr_TAG_c0.npz 'exact') vs between reads (truth spline error included). TAG list from files present."""
import sys, glob, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = sys.argv[1]
for s in sys.argv[2:]:
    R = []
    for f in sorted(glob.glob(f'{D}/*.sf_rp_{s}.npz')):
        tag = os.path.basename(f).split('.')[0]; a = np.load(f)['a']; e = np.load(f'{N}/t19/res/fkr_{tag}_c0.npz')['exact']; i = a[:, 0].astype(int)
        R.append(np.c_[a, e[i] & e[i - 1]])
    A = np.concatenate(R)
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 99), (2, 99)):
        m = (A[:, 1] >= lo) & (A[:, 1] < hi); x = m & (A[:, 8] > 0); b = m & (A[:, 8] == 0); acc = A[:, 5] == 2
        print(f"SFX {s:6s} turn {lo}-{hi:<3d} exact n {x.sum():6d} imu {np.median(A[x,2]):.3f}/{np.percentile(A[x,2],90):.3f} fix {np.median(A[x,3]):.3f}/{np.percentile(A[x,3],90):.3f} "
              f"| between n {b.sum():6d} imu {np.median(A[b,2]):.3f} fix {np.median(A[b,3]):.3f} | acc {100*acc[m].mean():4.1f}% corr {A[m&acc,4].mean() if (m&acc).any() else 0:.2f} mask {100*A[m,6].mean():4.1f}%")
