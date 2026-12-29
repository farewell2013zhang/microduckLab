# mh2.py WIN: per-frame wall directions. Each ToF frame's hits (robot frame) -> line directions by PCA of neighbours
# (10 cm, elongated); world angle = line angle + that frame's drifted heading. Window of WIN m: 4-theta circular mean.
# Compared with the mean true heading error over the same window (mod 90). Drift model as mh1.
import json, sys, math, numpy as np
D, RW, WIN, STEP = 2.0, 1.0, float(sys.argv[1]), 1.0
w90 = lambda a: (a + 45) % 90 - 45
def frame_dirs(z):
    if len(z) < 6: return []
    d2 = ((z[:, None] - z[None]) ** 2).sum(-1); out = []
    for i in range(len(z)):
        Q = z[d2[i] < 0.10 ** 2]
        if len(Q) < 4: continue
        ev, evec = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
        if ev[1] < 1e-6 or ev[0] / ev[1] > 0.1 or math.sqrt(ev[1]) < 0.02: continue
        out.append(math.atan2(evec[1, 1], evec[0, 1]))
    return out
rng = np.random.default_rng(1); allerr = []; cover = []
for s in (8, 9, 10, 11, 13, 14):
    R = [json.loads(l) for l in open(f'../mc_s{s}_L3.jsonl') if l.startswith('{"d_odom')]
    t = np.array([r['truth'] for r in R]); od = np.zeros_like(t); od[0] = t[0]; travel = [0.0]
    for k in range(1, len(t)):
        c, s_ = math.cos(-t[k-1, 2]), math.sin(-t[k-1, 2]); dx, dy = t[k, 0] - t[k-1, 0], t[k, 1] - t[k-1, 1]
        lx, ly = c * dx - s_ * dy, s_ * dx + c * dy; dth = (t[k, 2] - t[k-1, 2] + math.pi) % (2 * math.pi) - math.pi
        dl = math.hypot(lx, ly); travel.append(travel[-1] + dl); h = od[k-1, 2]
        od[k] = [od[k-1, 0] + math.cos(h) * lx - math.sin(h) * ly, od[k-1, 1] + math.sin(h) * lx + math.cos(h) * ly,
                 h + dth + math.radians(D) * dl + math.radians(RW) * math.sqrt(dl) * rng.standard_normal()]
    travel = np.array(travel)
    terr = np.degrees((od[:, 2] - t[:, 2] + math.pi) % (2 * math.pi) - math.pi)  # true heading error per frame
    ang = []  # (frame, world angle deg)
    for k, r in enumerate(R):
        zh = (r.get('mcl') or {}).get('zh') or []
        for a in frame_dirs(np.array(zh)) if len(zh) >= 6 else []:
            ang.append((k, math.degrees(a + od[k, 2])))
    ang = np.array(ang); ref = None; rows = []
    for m in np.arange(WIN, travel[-1], STEP):
        k1 = int(np.searchsorted(travel, m)); k0 = int(np.searchsorted(travel, m - WIN))
        sel = (ang[:, 0] >= k0) & (ang[:, 0] <= k1); A = np.radians(ang[sel, 1])
        if sel.sum() < 30: rows.append((np.nan, 0)); continue
        S, C = np.sin(4 * A).sum(), np.cos(4 * A).sum(); conf = math.hypot(S, C) / len(A)
        phi = math.degrees(math.atan2(S, C) / 4)
        # true: mean heading error over the window's frames that gave angles (circular)
        ks = ang[sel, 0].astype(int); te = math.degrees(math.atan2(np.sin(np.radians(terr[ks])).mean(), np.cos(np.radians(terr[ks])).mean()))
        if ref is None: ref = w90(phi - te)  # the map's own axis (first window, its error is known only to the test)
        rows.append((w90(phi - ref - te), conf))
    A = np.array(rows); ok = ~np.isnan(A[:, 0]); e = np.abs(A[ok, 0]); allerr += list(zip(e, A[ok, 1])); cover.append(ok.mean())
    print(f's{s}: windows {len(A)}, with estimate {ok.sum()}; |est-true| median {np.median(e):.1f} p90 {np.percentile(e,90):.1f} max {e.max():.1f}, >5 deg {(e>5).sum()}')
E = np.array(allerr)
print(f'ALL: median {np.median(E[:,0]):.1f} p90 {np.percentile(E[:,0],90):.1f} >5 deg {np.mean(E[:,0]>5)*100:.0f}%')
for cmin in (0.3, 0.5, 0.7):
    m = E[:, 1] >= cmin; print(f'  conf >= {cmin}: kept {m.mean()*100:.0f}%, median {np.median(E[m,0]):.1f} p90 {np.percentile(E[m,0],90):.1f} max {E[m,0].max():.1f}')
