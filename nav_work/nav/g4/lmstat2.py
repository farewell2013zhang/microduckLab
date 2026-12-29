"""lmstat2.py PAIRS.npz: per query spin the best-scoring other spin, accepted when score >= T and >= M x second.
right = < 1.0 m (same place); near = 1.0-1.5 m (not counted wrong, as placerec); WRONG = farther. Heading/translation error on accepted."""
import sys, numpy as np
P = np.load(sys.argv[1])['P']
for T in (3, 4, 5, 6):
    for M in (1.5, 2.0):
        right = near = wrong = miss = has = 0; he = []; te = []
        for sd in np.unique(P[:, 0]):
            for q in np.unique(P[P[:, 0] == sd, 1]):
                R = P[(P[:, 0] == sd) & (P[:, 1] == q)]
                h = (R[:, 3] < 1.0).any(); has += h
                b = R[np.argmax(R[:, 4])]
                acc = b[4] >= T and b[4] >= M * max(b[8], 1)
                if acc and b[3] < 1.5:
                    right += b[3] < 1.0; near += b[3] >= 1.0; he.append(abs(b[7])); te.append(b[9])
                elif acc:
                    wrong += 1
                elif h:
                    miss += 1
        x = f' | heading err median {np.median(he):.1f} max {max(he):.1f} deg, position err median {np.nanmedian(te):.2f} max {np.nanmax(te):.2f} m' if he else ''
        print(f'T {T} M {M}: with a spin < 1 m {has}: right {right}, near(1-1.5 m) {near}, WRONG {wrong}, missed {miss}{x}')
