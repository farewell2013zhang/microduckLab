# refit.py SEED: keyframes with chamfer cost > 2.5 or < 0.1 get 8 more starts; best kept. Writes kf_sSEED.npy in place.
import sys, numpy as np, math
seed = sys.argv[1]
src = open('kffit.py').read().split('rows = list(')[0]
sys.argv = ['x', seed]; exec(src)
K = np.load(f'kf_s{seed}.npy')
for i, r in enumerate(K):
    if 0.1 <= r[11] <= 2.5: continue
    n, t = f'{int(r[0]):05d}', list(r[2:5]); f = cost_fn(n, t)
    best_x, best_f = r[5:11].copy(), (r[11] if r[11] >= 0.1 else 99)
    for dyaw in (-0.14, 0, 0.14):
        for pitch in (0.25, 0.4):
            for z in (0.11, 0.15):
                b = C.minimize(f, [0, 0, dyaw, z, pitch, 0], options={'maxfev': 300})
                if 0.1 <= b.fun < best_f: best_x, best_f = b.x, b.fun
    C.render(t, best_x); pos, R = C.camstate()
    print(n, f'{r[11]:.2f} -> {best_f:.2f}', flush=True)
    K[i, 5:11] = best_x; K[i, 11] = best_f; K[i, 12:15] = pos; K[i, 15:24] = R.ravel()
np.save(f'kf_s{seed}.npy', K)
