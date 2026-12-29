# prstat.py PAIRS.npz...: per query keyframe take the best old keyframe (most inliers); accept when inliers >= T and
# best >= M x the best from a node more than 1 node away from the best one. Count: queries that HAVE a same-place
# keyframe (< 1 m, < 30 deg), accepted right (best pair near: < 1.5 m, < 45 deg), accepted wrong, missed.
# Heading: estimated yaw vs truth on accepted right pairs (sign fitted once over all files, printed).
import sys, numpy as np
P = np.vstack([np.load(f)['P'] for f in sys.argv[1:]])
c, q, j, k, s, yaw, d, dy, ov = P.T
same = ov >= 0.5; near = ov >= 0.2  # view overlap on the true map
ok = same & ~np.isnan(yaw) & (s >= 8)
sg = np.sign(np.nansum(yaw[ok] * dy[ok])) or 1.0
print(f'pairs {len(P)}, same-place pairs {same.sum()}, yaw sign {sg:+.0f}; inliers same-place median {np.median(s[same]):.0f} '
      f'p10 {np.percentile(s[same],10):.0f}; other pairs median {np.median(s[~near]):.0f} p99 {np.percentile(s[~near],99):.0f} max {s[~near].max():.0f}')
fileid = np.concatenate([np.full(len(np.load(f)['P']), i) for i, f in enumerate(sys.argv[1:])])
keys = np.unique(np.stack([fileid, q], 1), axis=0)
for T in (4, 6, 8, 10, 14):
    for M in (1.0, 1.5, 2.0):
        nq = has = right = wrong = miss = 0; yerr = []
        for fi, qq in keys:
            m = (fileid == fi) & (q == qq); i = np.where(m)[0]
            nq += 1; h = same[i].any(); has += h
            b = i[np.argmax(s[i])]
            other = i[abs(j[i] - j[b]) > 1]
            sec = s[other].max() if len(other) else 0
            acc = s[b] >= T and s[b] >= M * max(sec, 1)
            if acc and near[b]:
                right += 1
                if not np.isnan(yaw[b]): yerr.append(abs(np.degrees(sg * yaw[b] - dy[b])))
            elif acc:
                wrong += 1
            elif h:
                miss += 1
        ye = np.array(yerr)
        print(f'T {T:3d} M {M:.1f}: queries {nq}, with a same-place keyframe {has}, accepted right {right}, WRONG {wrong}, missed {miss}'
              + (f' | yaw err median {np.median(ye):.1f} p90 {np.percentile(ye,90):.1f} max {ye.max():.1f} deg' if len(ye) else ''))
