"""Moving edges one by one (user, 2026-11-10): each straight side of a piece gives its motion along its normal
(the aperture problem leaves the motion along it unknown); the first moving side fixes one direction, the next
one at another angle fixes the other; conflicts are recorded. Analysis only. Truth only labels the printout.
  python edge_vel.py file.npz frame [min_area]"""
import sys, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import edge_regions as ER
import motion_evidence as ME

R_IN, R_OUT, U, STEP = 6, 2, 16.0, 0.25
CORR = ER.CORR_LEN if hasattr(ER, 'CORR_LEN') else 2.0

def bil(img, xs, ys):
    return cv2.remap(img, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR)[0]

def sides(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        poly = cv2.approxPolyDP(c, 1.5, True)[:, 0, :].astype(float)
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            L = np.hypot(*(b - a))
            if L >= 8:
                out.append((a, b, L))
    return out

def side_motion(a, b, L, mask, now, then, valid, unit):
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    mid = (a + b) / 2
    p = np.round(mid + 3 * n).astype(int)
    if 0 <= p[1] < mask.shape[0] and 0 <= p[0] < mask.shape[1] and mask[p[1], p[0]]:
        n = -n  # outward
    ks = np.arange(2, L - 2, 1.0)
    pts = a[None] + ks[:, None] * t[None]
    offs = np.arange(-R_IN, R_OUT + 1, 1.0)
    P = pts[:, None, :] + offs[None, :, None] * n[None, None, :]
    px, py = P[..., 0].ravel(), P[..., 1].ravel()
    h, w = mask.shape
    if px.min() < U + 2 or py.min() < U + 2 or px.max() > w - U - 3 or py.max() > h - U - 3:
        return None
    pn = bil(now, px, py)
    us = np.arange(-U, U + STEP / 2, STEP)
    C = []
    for u in us:
        qx, qy = px - u * n[0], py - u * n[1]
        pt = bil(then, qx, qy)
        ok = bil(valid.astype(np.float32), qx, qy) > 0.5
        r = ((pn - pt) ** 2).sum(-1)
        C.append(r[ok].sum() / max(ok.mean(), 1e-3))
    C = np.array(C)
    i = int(np.argmin(C))
    if 0 < i < len(C) - 1:
        c2 = (C[i - 1] - 2 * C[i] + C[i + 1]) / STEP ** 2
        off = 0.5 * (C[i - 1] - C[i + 1]) / (C[i - 1] - 2 * C[i] + C[i + 1]) if c2 > 0 else 0.0
        u0 = us[i] + off * STEP
    else:
        c2, u0 = 0.0, us[i]
    npx = len(px)
    sig2 = max(unit, float(C[i]) / npx / 3.0)  # the noise, or the misfit at the best shift if larger (as _shift_cov)
    var = 2 * sig2 * CORR / max(c2, 1e-9)  # Laplace, one blurred-pixel correlation length along the side
    # a second dip elsewhere: how unique the match is
    far = np.abs(us - u0) > 2.0
    second = float(C[far].min()) if far.any() else np.inf
    return dict(n=n, mid=mid, L=L, u=float(u0), sd=float(np.sqrt(var)), cmin=float(C[i]), second=second, len=len(ks))

def main():
    path, f = sys.argv[1], int(sys.argv[2])
    min_area = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    z = np.load(path); K = z['K']
    R, t = z['flow_R'][f], z['flow_t'][f]; nrm, hh = z['sensor_normal'][f - 1], float(z['sensor_height'][f - 1])
    H = K @ (R + np.outer(t, nrm) / hh) @ np.linalg.inv(K)
    now, then = z['noisy'][f], z['noisy'][f - 1]
    cache = {}
    sn, st, valid, level = ER._frames(H, now, then, cache)
    unit = cache['unit']
    lab = ER.partition(now, ER.noise_edges(sn), ER.MIN_TEST)
    tg = z['target_alone'][f].astype(bool)
    cam = (K, (R, t, z['flow_cov'][f], (nrm, hh)))
    z1 = float(np.sqrt(ME.chi2_level(ME.ALPHA, 1)))
    global DRAW
    DRAW = cv2.cvtColor(now, cv2.COLOR_RGB2BGR).copy()
    for q in np.unique(lab):
        m = lab == q
        if q <= 0 or m.sum() < min_area or tg[m].mean() < 0.3 and not os.environ.get('ALL'):
            continue
        ys, xs = np.nonzero(m)
        sset = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
        print(f'piece {q}: {m.sum()} px, target share {tg[m].mean():.2f}, centre ({xs.mean():.0f},{ys.mean():.0f})')
        rows = []
        for a, b, L in sides(m):
            s = side_motion(a, b, L, m, sn, st, valid, unit)
            if s is None:
                continue
            proj = sset[0] @ s['n'] if sset is not None else np.array([0.0])
            lo, hi = float(proj.min()), float(proj.max())
            gap = max(lo - s['u'], s['u'] - hi, 0.0)
            s['still'] = (lo, hi); s['zmove'] = gap / s['sd']
            rows.append(s)
        rows.sort(key=lambda s: -s['zmove'])
        for s in rows:
            a_ = tuple(np.round(s['mid']).astype(int)); b_ = tuple(np.round(s['mid'] + 3 * s['u'] * s['n']).astype(int))
            col = (0, 0, 255) if s['zmove'] > z1 else (0, 200, 0)
            cv2.line(DRAW, tuple(np.round(s['mid'] - 0.5 * s['L'] * np.array([-s['n'][1], s['n'][0]])).astype(int)), tuple(np.round(s['mid'] + 0.5 * s['L'] * np.array([-s['n'][1], s['n'][0]])).astype(int)), col, 1)
            cv2.arrowedLine(DRAW, a_, b_, col, 1, tipLength=0.2)
        for s in rows:
            ang = np.degrees(np.arctan2(s['n'][1], s['n'][0]))
            print(f"   side at ({s['mid'][0]:.0f},{s['mid'][1]:.0f}) len {s['L']:.0f} normal {ang:6.0f} deg: u {s['u']:6.2f} +- {s['sd']:.2f}  still [{s['still'][0]:.1f},{s['still'][1]:.1f}]  z_move {s['zmove']:.1f}  unique {s['second']/max(s['cmin'],1e-9):.1f}")
        # one by one: the most certain moving side, then the next at another angle, then the rest checked
        mv = [s for s in rows if s['zmove'] > z1]
        if not mv:
            print('   no moving side'); continue
        first = mv[0]
        other = [s for s in mv[1:] if abs(first['n'][0]*s['n'][1]-first['n'][1]*s['n'][0]) > 0.5]
        A = np.array([s['n'] for s in [first] + other[:1]]); bb = np.array([s['u'] for s in [first] + other[:1]])
        W = np.array([1 / s['sd'] ** 2 for s in [first] + other[:1]])
        if len(A) == 1:
            v = first['u'] * first['n']
            print(f"   velocity: along {np.round(first['n'],2)} only: {first['u']:.2f} px (the other direction unknown so far)")
        else:
            v = np.linalg.solve((A * W[:, None]).T @ A, (A * W[:, None]).T @ bb)
            print(f"   velocity from two sides: {np.round(v, 2)}")
        for s in rows:
            if len(A) == 1 and abs(first['n'][0]*s['n'][1]-first['n'][1]*s['n'][0]) > 0.5:
                continue
            res = (s['n'] @ v - s['u']) / s['sd']
            if abs(res) > z1:
                print(f"   CONFLICT side at ({s['mid'][0]:.0f},{s['mid'][1]:.0f}) normal {np.degrees(np.arctan2(s['n'][1], s['n'][0])):.0f}: predicted {s['n'] @ v:.2f}, measured {s['u']:.2f}+-{s['sd']:.2f} (z {res:.1f})")

main()
if len(sys.argv) > 4:
    big = cv2.resize(DRAW, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(sys.argv[4], big)
