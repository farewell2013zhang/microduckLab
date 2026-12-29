"""nbst.py PKL SEED...: right / near / wrong / missed with the neighbour check. A neighbour with both overlap shares
>= OVF is testable; it disagrees when its f < DT. Accept = cam rules, f >= 0.8, no disagreeing neighbour
(and, with NEED=1, at least one testable neighbour with f >= DT)."""
import sys, pickle, numpy as np
D = pickle.load(open(sys.argv[1], 'rb')); P, NB = D['P'], D['NB']; C = np.load('lm2_pairs.npz')['P']; seeds = [int(x) for x in sys.argv[2:]]
OVF = 0.5
print('accepted (f >= 0.8) pairs, dist >= 1.5 m (wrong) and the neighbours (n, f, ov, ovrev):')
for r, nb in zip(P, NB):
    if r[6] >= 0.8 and r[3] >= 1.5:
        print(f'  s{int(r[0])} q{int(r[1])}->s{int(r[2])} {r[3]:.2f} m f {r[6]:.2f}:', [(n, round(f, 2), round(a, 2), round(b, 2)) for n, f, a, b in nb])
mr = [min([f for n, f, a, b in nb if a >= OVF and b >= OVF] or [9]) for r, nb in zip(P, NB)]
ok = (P[:, 6] >= 0.8) & (P[:, 3] < 1.0)
v = np.array(mr)[ok]; print('right pairs: no testable neighbour', int((v == 9).sum()), 'of', ok.sum(), '; min neighbour f quantiles', np.round(np.percentile(v[v < 9], [0, 2, 5, 10, 25, 50]), 2))
for NEED in (0, 1):
    for DT in (0.3, 0.4, 0.5, 0.6):
        tot = [0, 0, 0, 0]; wr = []
        for sd in seeds:
            has = {}
            for r in C[C[:, 0] == sd]:
                has[r[1]] = has.get(r[1], False) or r[3] < 1.0
            for q, h in has.items():
                idx = [i for i, r in enumerate(P) if r[0] == sd and r[1] == q and r[6] >= 0.8]
                good = []
                for i in idx:
                    t = [f for n, f, a, b in NB[i] if a >= OVF and b >= OVF]
                    if all(f >= DT for f in t) and (not NEED or t):
                        good.append(i)
                if not good:
                    tot[3] += bool(h); continue
                b = P[max(good, key=lambda i: P[i, 6] + 0.02 * P[i, 4])]
                k = 0 if b[3] < 1.0 else 1 if b[3] < 1.5 else 2
                tot[k] += 1
                if k == 2: wr.append((sd, int(q), int(b[2])))
        print(f'NEED {NEED} DT {DT}: right {tot[0]} near {tot[1]} WRONG {tot[2]} {wr} missed {tot[3]}')
