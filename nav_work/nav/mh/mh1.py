import json, sys, math, numpy as np
D, RW, WIN, STEP = 2.0, 1.0, float(sys.argv[1]) if len(sys.argv) > 1 else 2.0, 1.0
w90 = lambda a: (a + 45) % 90 - 45
def dominant(P):
    if len(P) < 30: return None, 0, 0
    P = np.unique(np.round(P / 0.02), axis=0) * 0.02  # 2 cm dedupe
    if len(P) < 20: return None, 0, 0
    d2 = ((P[:, None] - P[None]) ** 2).sum(-1); nb = d2 < 0.10 ** 2
    S, C, n = 0.0, 0.0, 0
    for i in range(len(P)):
        Q = P[nb[i]]
        if len(Q) < 5: continue
        ev, evec = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
        if ev[1] < 1e-6 or ev[0] / ev[1] > 0.15: continue  # not line-like
        a = math.atan2(evec[1, 1], evec[0, 1]); S += math.sin(4 * a); C += math.cos(4 * a); n += 1
    if n < 15: return None, 0, n
    return math.degrees(math.atan2(S, C) / 4), math.hypot(S, C) / n, n
rng = np.random.default_rng(1)
allerr = []
for s in (8, 9, 10, 11, 13, 14):
    R = [json.loads(l) for l in open(f'../mc_s{s}_L3.jsonl') if l.startswith('{"d_odom')]
    t = np.array([r['truth'] for r in R])
    # drifted pose: integrate truth increments with an extra heading error
    od = np.zeros_like(t); od[0] = t[0]; travel = [0.0]
    for k in range(1, len(t)):
        c, s_ = math.cos(-t[k-1, 2]), math.sin(-t[k-1, 2]); dx, dy = t[k, 0] - t[k-1, 0], t[k, 1] - t[k-1, 1]
        lx, ly = c * dx - s_ * dy, s_ * dx + c * dy; dth = (t[k, 2] - t[k-1, 2] + math.pi) % (2 * math.pi) - math.pi
        dl = math.hypot(lx, ly); travel.append(travel[-1] + dl)
        h = od[k-1, 2]
        od[k] = [od[k-1, 0] + math.cos(h) * lx - math.sin(h) * ly, od[k-1, 1] + math.sin(h) * lx + math.cos(h) * ly,
                 h + dth + math.radians(D) * dl + math.radians(RW) * math.sqrt(dl) * rng.standard_normal()]
    # recompute heading error exactly: od heading minus truth heading
    travel = np.array(travel)
    pts = []
    for k, r in enumerate(R):
        zh = (r.get('mcl') or {}).get('zh') or []
        if zh:
            z = np.array(zh); c, s_ = math.cos(od[k, 2]), math.sin(od[k, 2])
            pts.append((k, np.stack([od[k, 0] + c * z[:, 0] - s_ * z[:, 1], od[k, 1] + s_ * z[:, 0] + c * z[:, 1]], 1)))
    ref = None; rows = []
    for m in np.arange(WIN, travel[-1], STEP):
        k1 = int(np.searchsorted(travel, m)); k0 = int(np.searchsorted(travel, m - WIN))
        P = np.concatenate([p for k, p in pts if k0 <= k <= k1] or [np.zeros((0, 2))])
        if len(P) > 1500: P = P[rng.choice(len(P), 1500, replace=False)]
        phi, conf, n = dominant(P)
        if phi is None: rows.append((m, np.nan, np.nan, n)); continue
        if ref is None: ref = phi
        est = w90(phi - ref)
        tru = w90(math.degrees(od[k1, 2] - t[k1, 2]) - math.degrees(od[0, 2] - t[0, 2]))
        rows.append((m, est - tru, conf, n))
    A = np.array(rows); ok = ~np.isnan(A[:, 1]); e = np.abs(w90(A[ok, 1]))
    allerr += list(e)
    tot = math.degrees(od[-1, 2] - t[-1, 2])
    if not len(e): print(s, 'no estimates', A[:5]); continue
    print(f's{s}: travel {travel[-1]:.0f} m, drift at end {tot:+.0f} deg; windows {len(A)}, with estimate {ok.sum()}; |est-true| median {np.median(e):.1f} p90 {np.percentile(e,90):.1f} max {e.max():.1f}, >5 deg {(e>5).sum()}')
e = np.array(allerr); print(f'ALL: median {np.median(e):.1f} p90 {np.percentile(e,90):.1f} >5 deg {np.mean(e>5)*100:.0f}%')
