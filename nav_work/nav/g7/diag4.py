"""diag4.py: oracle map, no drift: for each query QS, score a grid round the truth (+-1.2 m / 0.2 m, +-50 deg / 2 deg)
with several scorers; print the rank of the truth cell (pos within 0.1 m, heading within 2 deg) per scorer."""
import os, sys, math, numpy as np
os.environ['ORACLE'] = '1'
sys.argv = ['strip2.py']
exec(open('strip2.py').read())
seed = 8
g, h, Rm, t, th = load_grid3(seed); PR = prior_map(g); fr = frames3(seed)
sp = spins([(f[0], f[1], f[2]) for f in fr]); walls = np.array([f[4] for f in fr])
pm_all = np.array([np.array(f[1][:2]) for f in fr]); hm_all = np.array([f[1][2] for f in fr])
CMo = ColourMap3(g, h); kn = 0


def blur(S):
    m = ~np.isnan(S[..., 0]); S0 = np.nan_to_num(S)
    k = (3, 3)
    num = np.stack([cv2.blur(np.ascontiguousarray(S0[..., c]), k) for c in range(3)], -1); den = cv2.blur(m.astype(np.float32), k)
    out = num / np.maximum(den, 1e-6)[..., None]; out[~m] = np.nan
    return out


def sc_pix(Q, P):
    d = np.linalg.norm(blur(Q) - blur(P), axis=2); ok = ~np.isnan(d)
    return (d[ok] < 15).mean() * min(1, ok.mean() / 0.3) if ok.any() else 0


def sc_grad(Q, P):
    """correlation of horizontal + vertical colour gradients (edges)"""
    Qb, Pb = blur(Q), blur(P); s = 0; n = 0
    for ax in (0, 1):
        gq = np.diff(Qb, axis=ax); gp = np.diff(Pb, axis=ax)
        ok = ~np.isnan(gq[..., 0]) & ~np.isnan(gp[..., 0])
        a, b = gq[ok].ravel(), gp[ok].ravel()
        s += (a * b).sum(); n += math.sqrt((a * a).sum() * (b * b).sum()) + 1e-6
    return s / n


for qi in [int(x) for x in os.environ.get('QS', '5,9,14,32').split(',')]:
    a, b = sp[qi]
    while kn < len(fr) and walls[kn] <= walls[a] - GAP:
        if kn % FSTEP == 0:
            C, Rwc = cam_pose(fr[kn][3], pm_all[kn][0], pm_all[kn][1], hm_all[kn]); CMo.add(lab(cv2.imread(fr[kn][0])), C, Rwc)
        kn += 1
    CMs = CMo.snapshot()
    od = np.array([fr[k][2][:2] for k in range(a, b + 1)]); cen = np.median(od, 0)
    near = [a + m for m in np.where(np.hypot(*(od - cen).T) <= QR)[0]]
    frs, hcs, fos = [], [], []
    for k in near:
        C, Rwc = cam_pose(fr[k][3], 0.0, 0.0, fr[k][2][2]); frs.append((lab(cv2.imread(fr[k][0])), Rwc)); hcs.append(C[2]); fos.append(np.hypot(C[0], C[1]))
    hc, fo = float(np.mean(hcs)), float(np.mean(fos)); Qo = query3(frs)
    off_true = math.degrees(float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in near]))))
    p_true = pm_all[near].mean(0)
    cand = [p_true + (dx, dy) for dx in np.arange(-1.2, 1.21, 0.2) for dy in np.arange(-1.2, 1.21, 0.2) if dx * dx + dy * dy <= 1.44]
    cand = [p for p in cand if free_ok(g, h, p)]
    R = {k: [] for k in ('units', 'pix', 'grad')}
    for p in cand:
        P, W = predict3(g, h, CMs, PR, p, hc, fo); U = units(P, W)
        tr = math.hypot(*(p - p_true)) < 0.1
        for o in np.arange(off_true - 50, off_true + 51, 2.0):
            Q = shift(Qo, o); qk = ~np.isnan(Q[..., 0]); cov = (qk & ~np.isnan(P[..., 0])).sum() / max(qk.sum(), 1)
            t_ = tr and abs(o - off_true) < 1.5
            R['units'].append((score(Q, P, W, U) * min(1, cov / COV), t_)); R['pix'].append((sc_pix(Q, P), t_)); R['grad'].append((sc_grad(Q, P), t_))
    msg = []
    for k, v in R.items():
        s = np.array([x[0] for x in v]); tt = np.array([x[1] for x in v])
        st = s[tt].max(); msg.append(f'{k}: truth {st:.3f} rank {(s > st).sum() + 1}/{len(s)} best {s.max():.3f}')
    print(f'q{qi} ({len(near)} frames):', ' | '.join(msg), flush=True)
