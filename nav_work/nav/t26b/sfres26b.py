"""t26b/sfres26.py ARM [ARM...]: camera-step rotation error vs the truth step (out/TAG.sf_ARM.npz from trk_r26), 12 tuning recs pooled,
split by true turn deg/frame. 'imu' = the REALSTEP=real sensors' step (same in every arm), 'fix' = after the arm's picture check.
Columns: frames, median / p90 error deg, share of frames with error > 0.5 deg, accepted share, mean |correction| deg on accepted frames,
share of accepted frames where the error grew."""
import sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
TB = [(0, 1), (1, 2), (2, 4), (4, 99), (0, 99)]
for k, arm in enumerate(sys.argv[1:]):
    A = np.concatenate([np.load(f'{N}/t26b/out/{t}.sf_rp_{arm}.npz')['a'] for t in TAGS])
    if k == 0:
        print('turn bin   frames | imu med p90 >0.5')
        for lo, hi in TB:
            m = (A[:, 1] >= lo) & (A[:, 1] < hi); e = A[m, 2]
            print(f"SFRES imu   {lo}-{hi:<3d} {m.sum():6d} | {np.median(e):.3f} {np.percentile(e,90):.3f} {100*(e>0.5).mean():5.1f}%")
    for lo, hi in TB:
        m = (A[:, 1] >= lo) & (A[:, 1] < hi); e = A[m, 3]; acc = A[m, 5] == 2
        worse = (A[m, 3] > A[m, 2] + 1e-6)[acc].mean() if acc.any() else 0
        print(f"SFRES {arm:5s} {lo}-{hi:<3d} {m.sum():6d} | {np.median(e):.3f} {np.percentile(e,90):.3f} {100*(e>0.5).mean():5.1f}% acc {100*acc.mean():5.1f}% corr {A[m,4][acc].mean() if acc.any() else 0:.3f} worse {100*worse:5.1f}% mask {100*A[m,6].mean():4.1f}%")
    print(f"SFMS {arm} refine ms mean {A[:,7].mean():.2f} p90 {np.percentile(A[:,7],90):.2f} (replay process, mixed cores)")
