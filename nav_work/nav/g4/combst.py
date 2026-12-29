"""combst.py SEED...: free-space (fsp.npz) + pinning DS=0 (pin.npz) combined; lists far candidates with their v."""
import sys, numpy as np
F = np.load('fsp.npz')['P']; Pn = np.load('pin.npz')['P']; C = np.load('lm2_pairs.npz')['P']; seeds = [int(x) for x in sys.argv[1:]]
pin = {(int(r[0]), int(r[1]), int(r[2])): r[6] - r[9] for r in Pn}
ds = np.array([pin.get((int(r[0]), int(r[1]), int(r[2])), np.nan) for r in F])
m = (F[:, 6] >= 0.8) & (F[:, 3] >= 1.0)
for r, d in zip(F[m], ds[m]):
    print(f'  far s{int(r[0])} q{int(r[1])}->s{int(r[2])} {r[3]:.2f} m cam {int(r[4])}/{int(r[5])} f {r[6]:.2f} v10 {r[9]:.3f} v15 {r[10]:.3f} v20 {r[11]:.3f} f-fs {d:.2f}')
for ci, D in ((9, 10), (10, 15), (11, 20)):
    for V in (0.10, 0.12, 0.15, 0.2, 1.0):
        for PIN in (0, 1):
            tot = [0, 0, 0, 0]; wr = []
            for sd in seeds:
                has = {}
                for r in C[C[:, 0] == sd]:
                    has[r[1]] = has.get(r[1], False) or r[3] < 1.0
                for q, h in has.items():
                    k_ = (F[:, 0] == sd) & (F[:, 1] == q) & (F[:, 6] >= 0.8) & (F[:, ci] <= V)
                    if PIN: k_ &= ~(ds < 0)
                    R = F[k_]
                    if not len(R):
                        tot[3] += bool(h); continue
                    b = R[np.argmax(R[:, 6] + 0.02 * R[:, 4])]
                    k = 0 if b[3] < 1.0 else 1 if b[3] < 1.5 else 2
                    tot[k] += 1
                    if k == 2: wr.append((sd, int(q), int(b[2])))
            print(f'D {D} V {V} pin {PIN}: right {tot[0]} near {tot[1]} WRONG {tot[2]} {wr} missed {tot[3]}')
