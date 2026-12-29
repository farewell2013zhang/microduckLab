"""relerr.py SEED: odometry vs truth relative camera motion over con2-style pairs (>= MINB travel), over the run"""
import sys, os, math, numpy as np
ARGV = sys.argv[:]; sys.argv = [ARGV[0], ARGV[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0])
out = []
for i in range(20, len(fr), 30):
    n, w = fr[i]
    Ci, Ri = pose(w - LAT, 'odom'); Ti, Si = pose(w - LAT, 'truth')
    for jj in range(i - 1, max(-1, i - 14), -1):
        Cj, Rj = pose(fr[jj][1] - LAT, 'odom')
        if np.hypot(*(Ci[:2] - Cj[:2])) >= MINB:
            break
    else:
        continue
    Tj, Sj = pose(fr[jj][1] - LAT, 'truth')
    # relative motion in camera-j frame
    do = Rj.T @ (Ci - Cj); dt = Sj.T @ (Ti - Tj)
    ro = Rj.T @ Ri; rt = Sj.T @ Si
    import cv2
    dr = np.degrees(cv2.Rodrigues(rt.T @ ro)[0][:, 0])
    yo = math.degrees(math.atan2(ro[1, 0], ro[0, 0])); yt = math.degrees(math.atan2(rt[1, 0], rt[0, 0]))
    out.append((n, np.linalg.norm(dt), *(do - dt) * 100, yt, yo - yt, *dr))
O = np.array(out)
print('n pairs', len(O), 'true base median', np.median(O[:, 1]).round(3))
print('translation err (cm, cam fwd/left/up) median abs', np.median(np.abs(O[:, 2:5]), 0).round(2), 'p90', np.percentile(np.abs(O[:, 2:5]), 90, 0).round(2))
print('true turn deg median abs', np.median(np.abs(O[:, 5])).round(2), '; yaw err median abs', np.median(np.abs(O[:, 6])).round(2), 'p90', np.percentile(np.abs(O[:, 6]), 90).round(2))
print('rot err (roll/pitch/yaw cam axes) median abs', np.median(np.abs(O[:, 7:]), 0).round(2), 'p90', np.percentile(np.abs(O[:, 7:]), 90, 0).round(2))
for r in O[np.argsort(-np.abs(O[:, 2]))][:5]:
    print('  worst', r.round(2).tolist())
