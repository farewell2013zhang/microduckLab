"""t7f/gain_test.py: synthetic global light step on photo_old frames (every 3rd evaluated frame): now *= g, + o (g 0.8-1.25,
o -10..10, per frame); background share above the no-step 1 % threshold and mover R@1%, ratio vs robust gain."""
import sys, numpy as np, cv2
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/epi_eval2.py').read().split("if __name__")[0]
exec(src)
rng = np.random.default_rng(5)
res = {m: {'bg0': [], 'mv0': [], 'bg1': [], 'mv1': []} for m in ('ratio', 'robust')}
for q, (name, now, prev, R, t, n, dd, K, frac, ign, light, lp) in enumerate(gen_photo('sensor')):
    if q % 3: continue
    lab = labels_from_frac(frac, ign); g, o = rng.choice([rng.uniform(0.8, 0.9), rng.uniform(1.1, 1.25)]), rng.uniform(-10, 10)
    now2 = np.clip(now.astype(np.float32) * g + o, 0, 255).astype(np.uint8)
    for m in res:
        E2.GAIN_MODE[0] = m
        z0, _ = epi_evidence(now, prev, R, t, K, n, dd); z1, _ = epi_evidence(now2, prev, R, t, K, n, dd)
        res[m]['bg0'].append(z0[lab == 0]); res[m]['mv0'].append(z0[lab > 0]); res[m]['bg1'].append(z1[lab == 0]); res[m]['mv1'].append(z1[lab > 0])
for m, r in res.items():
    b0, m0, b1, m1 = (np.concatenate(r[k]) for k in ('bg0', 'mv0', 'bg1', 'mv1'))
    th = np.quantile(b0, 0.99)
    print(m, f'thr {th:.2f}  no step: bg>thr {np.mean(b0 > th):.3f} R {np.mean(m0 > th):.3f} | light step: bg>thr {np.mean(b1 > th):.3f} R {np.mean(m1 > th):.3f}')
