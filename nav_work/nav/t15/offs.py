"""t15/offs.py TAG EVERY: picture residual of the truth-FK step with the render time shifted by a constant offset (fast pairs)."""
import sys, numpy as np, cv2
sys.argv = sys.argv[:1] + [sys.argv[1], sys.argv[2]]
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t15/src.py').read().split("rows = []")[0]
exec(src)
idx = [i for i in range(1, len(F['sim_t'])) if ok[i]][::every]
fks = {0: fk}
for o in (-40, -20, -10, -5, 5, 10, 20): fks[o] = np.load(f'{N}/t15/res/fk_{tag}_o{o}.npz')
res = {o: [] for o in fks}; rots = []
for i in idx:
    rel0 = None
    a, b = small(i - 1), small(i)
    for o, z in fks.items():
        pf = lambda j: (z['Rc'][j] @ M, z['C'][j])
        rel, stp, nrm, hg = step(pf, i)
        if o == 0: rots.append(np.linalg.norm(rv(rel)))
        dx, dy, r, mad = SF.residual(a, b, rel, stp, nrm, hg, K); res[o].append((np.hypot(dx, dy), mad))
rots = np.array(rots); fast = rots >= 2
for o in sorted(res):
    A = np.array(res[o]); print(f'offset {o:+d} ms: fast pairs {fast.sum()} resid px med {np.median(A[fast,0]):.2f} mean {A[fast,0].mean():.2f} | mad med {np.median(A[fast,1]):.2f}')
