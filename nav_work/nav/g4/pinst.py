"""pinst.py NPZ SEED...: right / near / wrong / missed with the pinning check (accept: cam rules, f >= 0.8,
f - fs >= DS and f - fr >= DR), grid over DS, DR. Right = chosen spin < 1 m; also prints pose errors of rights."""
import sys, numpy as np
P = np.load(sys.argv[1])['P']; C = np.load('lm2_pairs.npz')['P']; seeds = [int(x) for x in sys.argv[2:]]
ok = P[:, 6] >= 0.8
for name, m in (('right', ok & (P[:, 3] < 1.0)), ('wrong', ok & (P[:, 3] >= 1.5))):
    print(f'accepted {name} pairs: f-fs', np.round(np.sort(P[m, 6] - P[m, 9]), 2)[:12], ' f-fr', np.round(np.sort(P[m, 6] - P[m, 10]), 2)[:12])
for DS in (0, 0.05, 0.1, 0.15, 0.2, 0.25):
    for DR in (0, 0.05, 0.1, 0.15):
        tot = [0, 0, 0, 0]; wr = []; pe = []
        for sd in seeds:
            has = {}
            for r in C[C[:, 0] == sd]:
                has[r[1]] = has.get(r[1], False) or r[3] < 1.0
            for q, h in has.items():
                R = P[(P[:, 0] == sd) & (P[:, 1] == q) & (P[:, 6] >= 0.8) & (P[:, 6] - P[:, 9] >= DS) & (P[:, 6] - P[:, 10] >= DR)]
                if not len(R):
                    tot[3] += bool(h); continue
                b = R[np.argmax(R[:, 6] + 0.02 * R[:, 4])]
                k = 0 if b[3] < 1.0 else 1 if b[3] < 1.5 else 2
                tot[k] += 1
                if k == 2: wr.append((sd, int(q), int(b[2])))
                if k == 0: pe.append(b[8])
        print(f'DS {DS:.2f} DR {DR:.2f}: right {tot[0]} near {tot[1]} WRONG {tot[2]} {wr} missed {tot[3]} | right pos err max {max(pe):.2f}')
