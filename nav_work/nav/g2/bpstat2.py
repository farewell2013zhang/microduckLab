# bpstat2.py R YAWWIN FILES...: as bpstat but with the robot's prior: candidates = old keyframes whose true camera
# distance < R m (estimate + drift), and a pair's estimate counts only when its heading is within YAWWIN deg of the
# true relative heading (the drifted estimate's window; out-of-window best = no answer for that pair).
import sys, numpy as np
Rr, W = float(sys.argv[1]), float(sys.argv[2])
P = np.vstack([np.load(f) for f in sys.argv[3:]])
fid = np.concatenate([np.full(len(np.load(f)), i) for i, f in enumerate(sys.argv[3:])])
c, q, j, k, s, n, th, fw, lt, tht, fwt, ltt, ov = P.T
ye_all = abs((np.degrees(th - tht) + 180) % 360 - 180)
keep = (np.hypot(fwt, ltt) < Rr)
s = np.where(ye_all <= W, s, -1)
same, near = ov >= 0.5, ov >= 0.2
keys = np.unique(np.stack([fid, q], 1)[keep], axis=0)
print(f'prior: candidates < {Rr} m, yaw window +-{W} deg; pairs {keep.sum()}')
for T in (0.4, 0.5, 0.6, 0.7):
    for M in (0.0, 0.1, 0.2):
        nq = has = right = wrong = miss = 0; ye, pe = [], []
        for fi, qq in keys:
            i = np.where((fid == fi) & (q == qq) & keep)[0]
            nq += 1; h = same[i].any(); has += h
            b = i[np.argmax(s[i])]; o = i[abs(j[i] - j[b]) > 1]; sec = s[o].max() if len(o) else 0
            if s[b] >= T and s[b] - sec >= M:
                if near[b]: right += 1; ye.append(ye_all[b]); pe.append(np.hypot(fw[b] - fwt[b], lt[b] - ltt[b]))
                else: wrong += 1
            elif h: miss += 1
        ye, pe = np.array(ye), np.array(pe)
        print(f'T {T:.1f} M {M:.1f}: queries {nq}, with same-place {has}, right {right}, WRONG {wrong}, missed {miss}'
              + (f' | yaw err median {np.median(ye):.1f} p90 {np.percentile(ye,90):.1f} max {ye.max():.1f} | pos err median {np.median(pe):.2f} p90 {np.percentile(pe,90):.2f} m' if len(ye) else ''))
