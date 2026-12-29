# bpstat.py FILES...: per query keyframe take the best old keyframe (highest kappa); accept when score >= T and
# score - second >= M (second = best from a node more than 1 away from the best's node).
# same place: view overlap >= 0.5; near: >= 0.2. Accepted with overlap < 0.2 = WRONG.
# For right acceptances: yaw error and position error (B origin in A frame) vs camera-fit truth; "pose off" = yaw err > 5 deg.
import sys, numpy as np
P = np.vstack([np.load(f) for f in sys.argv[1:]])
fid = np.concatenate([np.full(len(np.load(f)), i) for i, f in enumerate(sys.argv[1:])])
c, q, j, k, s, n, th, fw, lt, tht, fwt, ltt, ov = P.T
same, near = ov >= 0.5, ov >= 0.2
print(f'pairs {len(P)}, same-place {same.sum()}; score same-place median {np.median(s[same]):.2f} p10 {np.percentile(s[same],10):.2f}; '
      f'not-near median {np.median(s[~near]):.2f} p99 {np.percentile(s[~near],99):.2f} max {s[~near].max():.2f}')
keys = np.unique(np.stack([fid, q], 1), axis=0)
for T in (0.4, 0.5, 0.6, 0.7):
    for M in (0.0, 0.1, 0.2):
        nq = has = right = wrong = miss = 0; ye, pe = [], []
        for fi, qq in keys:
            i = np.where((fid == fi) & (q == qq))[0]
            nq += 1; h = same[i].any(); has += h
            b = i[np.argmax(s[i])]; o = i[abs(j[i] - j[b]) > 1]; sec = s[o].max() if len(o) else 0
            if s[b] >= T and s[b] - sec >= M:
                if near[b]:
                    right += 1; ye.append(abs((np.degrees(th[b] - tht[b]) + 180) % 360 - 180)); pe.append(np.hypot(fw[b] - fwt[b], lt[b] - ltt[b]))
                else: wrong += 1
            elif h: miss += 1
        ye, pe = np.array(ye), np.array(pe)
        print(f'T {T:.1f} M {M:.1f}: queries {nq}, with same-place {has}, right {right}, WRONG {wrong}, missed {miss}'
              + (f' | yaw err median {np.median(ye):.1f} p90 {np.percentile(ye,90):.1f} max {ye.max():.1f}, >5deg {int((ye>5).sum())} | pos err median {np.median(pe):.2f} p90 {np.percentile(pe,90):.2f} m' if len(ye) else ''))
