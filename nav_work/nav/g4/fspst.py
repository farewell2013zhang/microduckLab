"""fspst.py NPZ SEED...: right / near / wrong / missed with the free-space check: accept = cam rules, f >= 0.8 and v_D <= V."""
import sys, numpy as np
P = np.load(sys.argv[1])['P']; C = np.load('lm2_pairs.npz')['P']; seeds = [int(x) for x in sys.argv[2:]]
for ci, D in ((9, 10), (10, 15), (11, 20)):
    ok = P[:, 6] >= 0.8
    print(f'D {D} cm: right pairs v quantiles 50/90/95/98/max', np.round(np.percentile(P[ok & (P[:, 3] < 1.0), ci], [50, 90, 95, 98, 100]), 3),
          '| wrong (>= 1.5 m) v', np.round(np.sort(P[ok & (P[:, 3] >= 1.5), ci]), 3))
for ci, D in ((9, 10), (10, 15), (11, 20)):
    for V in (0.02, 0.05, 0.08, 0.12, 1.0):
        tot = [0, 0, 0, 0]; wr = []
        for sd in seeds:
            has = {}
            for r in C[C[:, 0] == sd]:
                has[r[1]] = has.get(r[1], False) or r[3] < 1.0
            for q, h in has.items():
                R = P[(P[:, 0] == sd) & (P[:, 1] == q) & (P[:, 6] >= 0.8) & (P[:, ci] <= V)]
                if not len(R):
                    tot[3] += bool(h); continue
                b = R[np.argmax(R[:, 6] + 0.02 * R[:, 4])]
                k = 0 if b[3] < 1.0 else 1 if b[3] < 1.5 else 2
                tot[k] += 1
                if k == 2: wr.append((sd, int(q), int(b[2])))
        print(f'D {D} V {V}: right {tot[0]} near {tot[1]} WRONG {tot[2]} {wr} missed {tot[3]}')
