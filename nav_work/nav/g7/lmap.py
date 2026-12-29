"""lmap.py SEED...: step G by prediction from the map (user 2026-11-28: "在地图上找到可能的位置，然后和那些位置上预测会看到的比").
Landmark map: every landmark (vertical colour edge, lm.py) of every stored spin is placed on the own SLAM map where its
bearing ray from the spin centre first meets an obstacle cell (<= RMAX); entries of different spins with both side colours
within DE and positions within MERGE are one map landmark (count = sightings).
Query (a spin): its pose estimate = truth + synthetic drift (heading 20-45 deg, position 0.3-1.0 m, random sign/direction).
Candidates: free map cells within +-WIN m of the estimate (0.1 m grid), heading within +-HWIN deg of the estimate. At each
candidate position: the map landmarks in line of sight (ray on the map clear until within 0.1 m of the landmark, <= RMAX);
every colour-compatible pair (query landmark, visible map landmark) votes for heading = map bearing - query bearing
(1 deg bins, +-2 deg window, each query landmark once). Score = matched query landmarks. Best candidate; second = best
> 0.5 m or > 20 deg away. Map = spins ended >= GAP s before the query. Geometry from the run's final grid (leak noted).
Writes lmap_sSEED.npz rows (q, n_vis_true, score, second, pos_err, head_err, drift_pos, drift_head, n_map)."""
import sys, os, json, math, numpy as np
argv = sys.argv[1:]; sys.argv = ['lm.py']
os.environ.setdefault('GDATA', '2')
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g4/lm.py').read().split('rows = []')[0])
RMAX = float(os.environ.get('RMAX', '4')); MERGE = 0.15; WIN = float(os.environ.get('WIN', '1.2')); HWIN = math.radians(float(os.environ.get('HWIN', '50')))
GAP = float(os.environ.get('GAP', '30')); DRIFT = os.environ.get('DRIFT', '1') == '1'
rng = np.random.default_rng(int(os.environ.get('RSEED', '1')))


def load_grid(seed):
    b = open(f'{NAV}/g/gx_s{seed}.jsonl.slam.grid', 'rb').read(); nl = b.index(b'\n')
    h = json.loads(b[:nl]); g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h['h'], h['w'])
    S = json.load(open(f'{NAV}/g/gx_s{seed}.jsonl.slam.json')); N = [n for n in S['nodes'] if n['truth']]
    P = np.array([n['pose'][:2] for n in N]); Q = np.array([n['truth'][:2] for n in N])
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); Rm = (U @ Vt).T
    th = math.atan2(Rm[1, 0], Rm[0, 0]); t = qc - Rm @ pc
    return g, h, Rm, t, th


def blocked(g, h, X, Y):
    i = np.floor((X - h['x0']) / h['res']).astype(int); j = np.floor((Y - h['y0']) / h['res']).astype(int)
    out = (i < 0) | (j < 0) | (i >= h['w']) | (j >= h['h'])
    v = np.full(X.shape, 3, np.uint8); ok = ~out; v[ok] = g[j[ok], i[ok]]
    return v


def raycast(g, h, p, ang):
    """first obstacle point along each angle from p (nan if unknown / off map first or none within RMAX)"""
    r = np.arange(0.05, RMAX, 0.025)
    X = p[0] + np.cos(ang)[:, None] * r; Y = p[1] + np.sin(ang)[:, None] * r
    v = blocked(g, h, X, Y)
    out = np.full((len(ang), 2), np.nan)
    for k in range(len(ang)):
        w = np.where((v[k] == 1) | (v[k] == 3))[0]
        if len(w) and v[k, w[0]] == 1:
            out[k] = (X[k, w[0]], Y[k, w[0]])
    return out


def visible(g, h, p, LP):
    d = LP - p; dist = np.hypot(d[:, 0], d[:, 1])
    s = np.linspace(0, 1, 80)[None, :]
    X = p[0] + d[:, 0:1] * s; Y = p[1] + d[:, 1:2] * s
    v = blocked(g, h, X, Y)
    near_end = (dist[:, None] * (1 - s)) < 0.1
    clear = ~(((v == 1) | (v == 2)) & ~near_end).any(1)
    return clear & (dist <= RMAX) & (dist > 0.2)


rows_all = {}
for seed in map(int, argv):
    g, h, Rm, t, th = load_grid(seed)
    fr = frames(seed); sp = spins(fr)
    walls = [float(l.split()[1]) for l in open(f'{CAMD(seed)}/index.txt')]
    SP = []
    for a, b in sp:
        ms = spin_marks(fr, a, b)
        off_w = float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
        pw = np.mean([fr[k][1][:2] for k in range(a, b + 1)], 0)
        pm = Rm.T @ (pw - t); off_m = off_w - th
        bq = np.array([m['b'] for m in ms]); L = np.array([m['L'] for m in ms]); R_ = np.array([m['R'] for m in ms])
        hit = raycast(g, h, pm, bq + off_m) if len(ms) else np.zeros((0, 2))
        SP.append(dict(t0=walls[a], t1=walls[b], pm=pm, off=off_m, b=bq, L=L, R=R_, hit=hit))
    print(f's{seed}: {len(SP)} spins, landmarks placed on the map {[int((~np.isnan(s["hit"][:, 0])).sum()) for s in SP]} of {[len(s["b"]) for s in SP]}')
    rows = []
    for qi, Q in enumerate(SP):
        # landmark map from spins ended >= GAP s before this one
        ent = []
        for S in SP:
            if S['t1'] <= Q['t0'] - GAP:
                for k in range(len(S['b'])):
                    if not np.isnan(S['hit'][k, 0]):
                        ent.append((S['hit'][k], S['L'][k], S['R'][k]))
        M = []
        for p, L, R_ in ent:
            for m in M:
                if np.hypot(*(m['p'] - p)) < MERGE and np.linalg.norm(m['L'] - L) < DE and np.linalg.norm(m['R'] - R_) < DE:
                    m['ps'].append(p); m['n'] += 1; m['p'] = np.mean(m['ps'], 0); break
            else:
                M.append(dict(p=p, L=L, R=R_, n=1, ps=[p]))
        if len(M) == 0 or len(Q['b']) == 0:
            rows.append((qi, 0, 0, 0, np.nan, np.nan, 0, 0, len(M))); continue
        LP = np.array([m['p'] for m in M]); LL = np.array([m['L'] for m in M]); LR = np.array([m['R'] for m in M])
        comp = (np.linalg.norm(Q['L'][:, None] - LL[None], axis=2) < DE) & (np.linalg.norm(Q['R'][:, None] - LR[None], axis=2) < DE)
        n_vis_true = int(visible(g, h, Q['pm'], LP).sum())
        if DRIFT:
            dh = math.radians(rng.uniform(20, 45)) * rng.choice([-1, 1]); a_ = rng.uniform(0, 2 * math.pi); dr = rng.uniform(0.3, 1.0)
        else:
            dh, a_, dr = 0.0, 0.0, 0.0
        est = Q['pm'] + dr * np.array([math.cos(a_), math.sin(a_)]); est_off = Q['off'] + dh
        best = []
        for dx in np.arange(-WIN, WIN + 1e-9, 0.1):
            for dy in np.arange(-WIN, WIN + 1e-9, 0.1):
                if dx * dx + dy * dy > WIN * WIN:
                    continue
                p = est + (dx, dy)
                # free and not inside an obstacle's 10 cm
                ring = p + 0.1 * np.stack([np.cos(np.arange(8) * math.pi / 4), np.sin(np.arange(8) * math.pi / 4)], 1)
                if blocked(g, h, np.array([p[0]]), np.array([p[1]]))[0] != 0 or (blocked(g, h, ring[:, 0], ring[:, 1]) == 1).any():
                    continue
                vis = visible(g, h, p, LP)
                qi_, li_ = np.where(comp & vis[None])
                if len(qi_) == 0:
                    continue
                beta = np.arctan2(LP[li_, 1] - p[1], LP[li_, 0] - p[0])
                off = (beta - Q['b'][qi_] - est_off + math.pi) % (2 * math.pi) - math.pi
                okw = np.abs(off) <= HWIN
                qi_, off = qi_[okw], off[okw]
                for c in np.radians(np.arange(-math.degrees(HWIN), math.degrees(HWIN) + 1, 1.0)):
                    sel = np.abs(off - c) <= math.radians(2)
                    n = len(set(qi_[sel].tolist()))
                    if n:
                        best.append((n, p[0], p[1], est_off + c))
        if not best:
            rows.append((qi, n_vis_true, 0, 0, np.nan, np.nan, dr, math.degrees(dh), len(M))); continue
        B = np.array(best); k = int(np.argmax(B[:, 0])); n, x, y, o = B[k]
        far = (np.hypot(B[:, 1] - x, B[:, 2] - y) > 0.5) | (np.abs((B[:, 3] - o + math.pi) % (2 * math.pi) - math.pi) > math.radians(20))
        sec = B[far, 0].max() if far.any() else 0
        pe = float(np.hypot(x - Q['pm'][0], y - Q['pm'][1])); he = math.degrees((o - Q['off'] + math.pi) % (2 * math.pi) - math.pi)
        rows.append((qi, n_vis_true, n, sec, pe, he, dr, math.degrees(dh), len(M)))
        print(f'  q{qi}: map {len(M)} landmarks, visible at truth {n_vis_true}; best {int(n)} second {int(sec)}; pos err {pe:.2f} heading err {he:.1f} (drift {dr:.2f} m {math.degrees(dh):.0f} deg)', flush=True)
    np.savez(f'lmap_s{seed}{os.environ.get("TAG", "")}.npz', P=np.array(rows, float))
