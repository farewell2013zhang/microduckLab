"""st2.py NPZ SEED...: right / near / wrong / missed per seed at the fixed s8/s9 thresholds (cam >= T, ratio 1.5, f >= F)"""
import sys, numpy as np
P = np.load(sys.argv[1])['P']; C = np.load('lm2_pairs.npz')['P']; seeds = [int(x) for x in sys.argv[2:]]
for T, F in ((2, 0.8), (3, 0.8), (2, 0.9)):
    tot = [0, 0, 0, 0]
    for sd in seeds:
        has = {}
        for r in C[C[:, 0] == sd]:
            has[r[1]] = has.get(r[1], False) or r[3] < 1.0
        res = [0, 0, 0, 0]; miss = []; wrong = []; he = []; pe = []
        for q, h in has.items():
            R = P[(P[:, 0] == sd) & (P[:, 1] == q) & (P[:, 4] >= T) & (P[:, 4] >= 1.5 * np.maximum(P[:, 5], 1)) & (P[:, 6] >= F)]
            if not len(R):
                if h:
                    res[3] += 1; miss.append(int(q))
                continue
            b = R[np.argmax(R[:, 6] + 0.02 * R[:, 4])]
            k = 0 if b[3] < 1.0 else 1 if b[3] < 1.5 else 2
            res[k] += 1
            if k == 0:
                he.append(abs(b[7])); pe.append(b[8])
            if k == 2:
                wrong.append((int(q), int(b[2]), round(float(b[3]), 2)))
        tot = [a + b for a, b in zip(tot, res)]
        print(f'cam>={T} f>={F} s{sd}: spins {len(has)}, with a spin within 1 m {sum(has.values())}: right {res[0]}, near {res[1]}, WRONG {res[2]} {wrong}, missed {res[3]} {miss}'
              + (f' | heading max {max(he):.1f}, pos max {max(pe):.2f}' if he else ''))
    print(f'  total: right {tot[0]}, near {tot[1]}, WRONG {tot[2]}, missed {tot[3]}')
