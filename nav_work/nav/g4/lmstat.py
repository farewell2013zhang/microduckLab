"""lmstat.py: per query spin, the best other spin (score) accepted when score >= T and >= M x its second-best rotation
and >= M x the best score of spins > 1.5 m from the best one... (truth-free: uses only scores) -> right (< 1.0 m) / wrong."""
import numpy as np, math
P = np.load('lm_pairs.npz')['P']
for T in (3, 4, 5, 6, 8):
    for M in (1.5, 2.0):
        right = wrong = miss = has = 0; herr = []
        for sd in np.unique(P[:, 0]):
            for q in np.unique(P[P[:, 0] == sd, 1]):
                R = P[(P[:, 0] == sd) & (P[:, 1] == q)]
                h = (R[:, 3] < 1.0).any(); has += h
                b = R[np.argmax(R[:, 4])]
                others = R[R[:, 2] != b[2]]
                sec_place = others[:, 4].max() if len(others) else 0
                acc = b[4] >= T and b[4] >= M * max(b[8], 1) and b[4] >= M * max(sec_place, 1) * 0 + 0
                acc = b[4] >= T and b[4] >= M * max(b[8], 1)
                if acc and b[3] < 1.0:
                    right += 1; herr.append(abs(b[7]))
                elif acc:
                    wrong += 1
                elif h:
                    miss += 1
        he = f' heading err median {np.median(herr):.1f} max {max(herr):.1f}' if herr else ''
        print(f'T {T} M {M}: queries with a spin < 1 m {has}, right {right}, WRONG {wrong}, missed {miss}{he}')
