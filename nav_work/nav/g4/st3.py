"""st3.py SEED...: camera route (tofver_ovl*.npz, cam >= 2, ratio 1.5, f >= 0.8) plus the shape route (shape_sSEED.npz)
for the queries the camera route left unanswered. Shape route: candidates with f >= FT; implied query pose in the map
= stored spin pose (lm_info) composed with (th, d); best = most camera votes (then f); accept when cam >= CT,
f >= FT and cam >= RT * max(best rival cam, 1), a rival = a candidate whose implied pose is > 0.5 m or > 20 deg away
with f >= FT - FR. Shape answer right = chosen spin < 1 m and heading err < 5 deg and pos err < 0.2 m;
near/wrong otherwise (wrong also = close spin but wrong pose). Env: CAMNPZ, FT 0.8, CT 2, RT 1.5, FR 0.1."""
import sys, os, math, numpy as np
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
FT = float(os.environ.get('FT', '0.8')); CT = float(os.environ.get('CT', '2')); RT = float(os.environ.get('RT', '1.5')); FR = float(os.environ.get('FR', '0.1'))
P = np.load(os.environ.get('CAMNPZ', 'tofver_ovl0.5.npz'))['P']; C = np.load('lm2_pairs.npz')['P']
tot = dict(cam=0, shape_right=0, shape_near=0, shape_wrong=0, missed=0)
for sd in map(int, sys.argv[1:]):
    info = np.load(f'lm_info_s{sd}.npy'); S = np.load(f'shape_s{sd}.npz')['P']
    has = {}
    for r in C[C[:, 0] == sd]:
        has[int(r[1])] = has.get(int(r[1]), False) or r[3] < 1.0
    camq, out = set(), []
    for q in has:
        R = P[(P[:, 0] == sd) & (P[:, 1] == q) & (P[:, 4] >= 2) & (P[:, 4] >= 1.5 * np.maximum(P[:, 5], 1)) & (P[:, 6] >= 0.8)]
        if len(R):
            camq.add(q)
    res = dict(right=[], near=[], wrong=[], missed=[])
    for q, h in has.items():
        if q in camq:
            continue
        R = S[(S[:, 1] == q) & (S[:, 5] >= FT - FR)]
        if len(R):
            sp = info[R[:, 2].astype(int)]
            c, s_ = np.cos(sp[:, 2]), np.sin(sp[:, 2])
            wx = sp[:, 0] + c * R[:, 9] - s_ * R[:, 10]; wy = sp[:, 1] + s_ * R[:, 9] + c * R[:, 10]; wt = sp[:, 2] + R[:, 8]
            ok = np.where(R[:, 5] >= FT)[0]
        if not len(R) or not len(ok):
            if h:
                res['missed'].append(q)
            continue
        b = ok[np.lexsort((-R[ok, 5], -R[ok, 4]))[0]]
        riv = (np.hypot(wx - wx[b], wy - wy[b]) > 0.5) | (np.abs(np.angle(np.exp(1j * (wt - wt[b])))) > math.radians(20))
        rc = R[riv, 4].max() if riv.any() else 0
        if R[b, 4] >= CT and R[b, 4] >= RT * max(rc, 1):
            d, he, pe = R[b, 3], R[b, 6], R[b, 7]
            k = 'right' if d < 1.0 and abs(he) < 5 and pe < 0.2 else 'near' if d < 1.5 and abs(he) < 10 else 'wrong'
            res[k].append((q, int(R[b, 2]), round(float(d), 2), round(float(he), 1), round(float(pe), 2), int(R[b, 4]), int(rc), round(float(R[b, 5]), 2)))
        elif h:
            res['missed'].append((q, 'best', int(R[b, 4]), 'rival', int(rc), 'd', round(float(R[b, 3]), 2)))
    print(f's{sd}: camera route answered {len(camq)}; shape route right {len(res["right"])}, near {len(res["near"])}, WRONG {len(res["wrong"])} {res["wrong"]}, still missed {len(res["missed"])} {res["missed"]}')
    print('   shape right:', res['right'], ' near:', res['near'])
    tot['cam'] += len(camq); tot['shape_right'] += len(res['right']); tot['shape_near'] += len(res['near']); tot['shape_wrong'] += len(res['wrong']); tot['missed'] += len(res['missed'])
print(f'FT {FT} CT {CT} RT {RT} FR {FR} total', tot)
