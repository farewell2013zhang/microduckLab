"""st4.py NPZ SEED...: as st2, with tofver ONEDIR rows (col 10 > 0 = scored in one direction only) accepted only when
cam >= CT1 and cam >= R1 * max(second, 1) and f >= F1; a grid of (CT1, R1, F1) is printed."""
import sys, numpy as np
P = np.load(sys.argv[1])['P']; C = np.load('lm2_pairs.npz')['P']; seeds = [int(x) for x in sys.argv[2:]]
def run(CT1, R1, F1, show=False):
    tot = [0, 0, 0, 0]; det = []
    for sd in seeds:
        has = {}
        for r in C[C[:, 0] == sd]:
            has[r[1]] = has.get(r[1], False) or r[3] < 1.0
        for q, h in has.items():
            R = P[(P[:, 0] == sd) & (P[:, 1] == q)]
            two = (R[:, 10] == 0) & (R[:, 4] >= 2) & (R[:, 4] >= 1.5 * np.maximum(R[:, 5], 1)) & (R[:, 6] >= 0.8)
            one = (R[:, 10] > 0) & (R[:, 4] >= CT1) & (R[:, 4] >= R1 * np.maximum(R[:, 5], 1)) & (R[:, 6] >= F1)
            R = R[two | one]
            if not len(R):
                tot[3] += h; det += [('miss', sd, int(q))] if h else []; continue
            b = R[np.argmax(R[:, 6] + 0.02 * R[:, 4])]
            k = 0 if b[3] < 1.0 else 1 if b[3] < 1.5 else 2
            tot[k] += 1
            if b[10] > 0 or k == 2:
                det.append(('ONE' if b[10] > 0 else 'two', ['right', 'near', 'WRONG'][k], sd, int(q), int(b[2]), round(b[3], 2), f'cam {int(b[4])}/{int(b[5])} f {b[6]:.2f} he {b[7]:.1f} pe {b[8]:.2f}'))
    print(f'CT1 {CT1} R1 {R1} F1 {F1}: right {tot[0]}, near {tot[1]}, WRONG {tot[2]}, missed {tot[3]}')
    if show:
        for d in det: print('   ', d)
for CT1 in (2, 3, 4):
    for R1 in (1.5, 2):
        for F1 in (0.8, 0.9):
            run(CT1, R1, F1, show=(CT1, R1, F1) == (4, 1.5, 0.8))
