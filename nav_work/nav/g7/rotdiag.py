"""rotdiag.py SEED: per frame, the rotation correction the floor edges ask for (con2 grid, TFIT=0) vs the yaw / pitch rate
-> is the correction a timing error (proportional to the rate)?"""
import sys, os, math, numpy as np
os.environ['TFIT'] = '0'
ARGV = sys.argv[:]; sys.argv = [ARGV[0], ARGV[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0])
out = []
for i in range(20, len(fr), int(os.environ.get('STEP', '100'))):
    A = analyse(i)
    if A is None:
        continue
    n, w = fr[i]; wj = fr[A['j']][1]
    def yp(t):
        C, Rr = pose(t); return math.atan2(Rr[1, 0], Rr[0, 0]), math.asin(np.clip(Rr[2, 0], -1, 1))
    ri = [(a - b) / 0.1 for a, b in zip(yp(w - LAT + 0.05), yp(w - LAT - 0.05))]
    rj = [(a - b) / 0.1 for a, b in zip(yp(wj - LAT + 0.05), yp(wj - LAT - 0.05))]
    out.append((n, A['rc'][0], A['rc'][1], A['rc'][2], math.degrees(ri[0]), math.degrees(rj[0]), math.degrees(ri[1]), math.degrees(rj[1]), w - wj))
O = np.array(out); np.save('rotdiag_s%s.npy' % ARGV[1], O)
for r in O:
    print(' '.join(f'{x:7.2f}' for x in r))
# fit correction yaw = k * (rate_j - rate_i)? (camera j rotated to match i; a timing error dt on both gives a*(rate_j - rate_i)... print corr)
g = O[:, 3] < 2.5
for nm, c, x in (('yaw', 1, O[:, 5] - O[:, 4]), ('yaw rate j', 1, O[:, 5]), ('pitch', 2, O[:, 7] - O[:, 6]), ('pitch rate j', 2, O[:, 7])):
    print(nm, 'corr', np.corrcoef(O[g, c], x[g])[0, 1].round(2), 'slope s', (np.polyfit(x[g], O[g, c], 1)[0]).round(3))
