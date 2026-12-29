"""posts.py SEED [anchor indices to draw]: step G things v1 (user OK 2026-11-28, after the offline-tracker lessons):
 1. colour proposes vertical edges per frame (vert.py image_edges);
 2. appearance holds the identity: frame-to-frame tracking inside the window by bearing (+-ATR deg, poses from
    odometry) and the colours on both sides of the edge (Lab, < CTR); one-frame gaps allowed;
 3. walking parallax checks: a track with >= MINOBS frames and >= MINSP deg bearing spread is triangulated in 2D from
    the odometry poses; kept if every bearing fits within RESA deg; else it gives no evidence (untestable != evidence);
 4. matching, not a grid: pairs of posts vs pairs of map corners with the same spacing give a pose (SE2), the other
    posts vote (within INL m of a corner); accept only with >= MINV votes and a margin over the best distinct rival.
Drift test as corr.py: window placed by the anchor's true pose + random drift (<= 0.5 m, <= 20 deg)."""
import sys, os, math, numpy as np, cv2
MYARGS = sys.argv[:]
sys.argv = [MYARGS[0], MYARGS[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/corr.py').read().split('\nrng = np.random')[0])
WIN = int(os.environ.get('WIN', '30')); ATR = float(os.environ.get('ATR', '1.5')); CTR = float(os.environ.get('CTR', '18'))
MINOBS = int(os.environ.get('MINOBS', '5')); MINSP = float(os.environ.get('MINSP', '2')); RESA = float(os.environ.get('RESA', '0.6'))
INL = float(os.environ.get('INL', '0.10')); MINV = int(os.environ.get('MINV', '3'))


def side_cols(L, e):
    """mean Lab in 4-px strips left / right of the edge line (x = a*y + b) over the middle 80% of the run"""
    y0, y1 = e[1], e[2]; ys_ = np.arange(int(y0 + 0.1 * (y1 - y0)), int(y1 - 0.1 * (y1 - y0)) + 1)
    if len(ys_) < 3:
        ys_ = np.arange(y0, y1 + 1)
    xs_ = e[6][0] * ys_ + e[6][1]
    out = []
    for off in ((-7, -3), (3, 7)):
        px = np.clip((xs_[:, None] + np.arange(off[0], off[1] + 1)[None]).astype(int), 0, 359)
        out.append(L[np.repeat(ys_[:, None], px.shape[1], 1), px].reshape(-1, 3).mean(0))
    return out


WHY = {}


def window_posts(i, src='odom'):
    """tracks + triangulated posts for the window ending at index i, in the src world frame"""
    idx = list(range(i - WIN + 1, i + 1))
    WHY.clear()
    obs = []   # per frame: list of (az_world, left Lab, right Lab, up, C xy, edge)
    for k in idx:
        C_, R_ = pose(fr[k][1] - LAT, src); im = cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg')
        L = lab(cv2.GaussianBlur(cv2.medianBlur(im, 5), (5, 5), 0))
        row = []
        for e in image_edges(im, R_):
            l_, r_ = side_cols(L, e); row.append((e[0], l_, r_, e[4], C_[:2].copy(), e))
        obs.append(row)
    # per-frame rotation offset: the whole edge set of a frame shifts together by several degrees against the previous
    # frame (head pose vs image timing; f2397->f2398 about -4 deg). Matching, not a grid: every (edge, previous edge)
    # pair with similar side colours proposes a shift; the shift most pairs agree on (within 0.4 deg) wins, refined
    # by the median of its pairs. Offsets are chained, then their window mean is removed (average head pose trusted).
    OFF = [0.0]
    for f in range(1, len(obs)):
        prop = []
        for o in obs[f]:
            for p in obs[f - 1]:
                d_ = wrap(o[0] + 0 - (p[0] + OFF[-1]))
                if abs(d_) < 10 and max(np.linalg.norm(o[1] - p[1]), np.linalg.norm(o[2] - p[2])) < CTR:
                    prop.append(-d_)
        if not prop:
            OFF.append(OFF[-1]); continue
        prop = np.array(prop); cnt = [(np.abs(prop - c) < 0.4).sum() for c in prop]
        c0 = prop[int(np.argmax(cnt))]; OFF.append(float(np.median(prop[np.abs(prop - c0) < 0.4])))
    OFF = np.array(OFF) - np.mean(OFF)   # chained frame shifts: tried 2026-11-28, wrong (world bearings are already stable); off by default
    if not int(os.environ.get('CHAIN', '0')):
        OFF[:] = 0.0
    WHY['off'] = np.round(OFF, 1).tolist()
    tracks = []; live = []   # live: (track id, last frame offset)
    for f, row in enumerate(obs):
        used = set(); new_live = []
        for tid, lf in live:
            if f - lf > 4:
                continue
            last = tracks[tid][-1]; best = None
            for q, o in enumerate(row):
                if q in used:
                    continue
                da = abs(wrap(o[0] + OFF[f] - last[1][0] - OFF[last[0]]))
                # one side is the thing itself (stable); the other may be changing background behind a silhouette
                dc = min(np.linalg.norm(o[1] - last[1][1]), np.linalg.norm(o[2] - last[1][2]))
                if da < ATR and dc < CTR:
                    sc_ = da / ATR + dc / CTR
                    if best is None or sc_ < best[0]:
                        best = (sc_, q)
            if best is not None:
                used.add(best[1]); tracks[tid].append((f, row[best[1]])); new_live.append((tid, f))
            else:
                new_live.append((tid, lf))
        for q, o in enumerate(row):
            if q not in used:
                tracks.append([(f, o)]); new_live.append((len(tracks) - 1, f))
        live = new_live
    # triangulation with per-frame rotation offsets (bundle-lite): triangulate every usable track, take each frame's
    # median bearing residual over the tracks it sees as that frame's offset (window mean 0), re-triangulate; 4 rounds
    cand = []
    for t in tracks:
        if len(t) < MINOBS:
            WHY['short'] = WHY.get('short', 0) + 1; continue
        cand.append(t)
    foff = np.zeros(len(obs))

    def tri(t):
        az = np.radians([o[0] + foff[f] for f, o in t]); Cs = np.array([o[4] for _, o in t])
        D = np.stack([np.cos(az), np.sin(az)], 1)
        A = np.zeros((2, 2)); b = np.zeros(2)
        for d_, c_ in zip(D, Cs):
            M_ = np.eye(2) - np.outer(d_, d_); A += M_; b += M_ @ c_
        if np.linalg.cond(A) > 1e6:
            return None
        P = np.linalg.solve(A, b); v = P - Cs
        res = np.degrees([math.atan2(dd[0] * vv[1] - dd[1] * vv[0], vv @ dd) for vv, dd in zip(v, D)])  # + = P left of the ray
        return P, v, D, res, az, Cs
    for rnd in range(int(os.environ.get('BAR', '4'))):
        per = [[] for _ in obs]
        for t in cand:
            r = tri(t)
            if r is None or np.any((r[1] * r[2]).sum(1) <= 0.05):
                continue
            for (f, _), e in zip(t, r[3]):
                per[f].append(e)
        new = np.array([np.median(p) if len(p) >= 2 else 0.0 for p in per])
        foff = foff + new; foff -= foff.mean()
    WHY['foff'] = np.round(foff, 1).tolist()
    posts = []
    for t in cand:
        # robust: drop the worst observation while any bearing misses by > RESA (association slips onto a neighbour)
        while len(t) >= MINOBS:
            r = tri(t)
            if r is None or np.abs(r[3]).max() <= RESA:
                break
            t = [x for q, x in enumerate(t) if q != int(np.argmax(np.abs(r[3])))]
        if len(t) < MINOBS:
            WHY['slipped'] = WHY.get('slipped', 0) + 1; continue
        r = tri(t)
        if r is None:
            WHY['cond'] = WHY.get('cond', 0) + 1; continue
        P, v, D, res, az, Cs = r
        if math.degrees(np.ptp(np.unwrap(az))) < MINSP and np.ptp(Cs, 0).max() < 0.15:
            WHY['nospread'] = WHY.get('nospread', 0) + 1; continue
        if np.any((v * D).sum(1) <= 0.05):
            WHY['behind'] = WHY.get('behind', 0) + 1; continue
        res = np.abs(res)
        if res.max() > RESA or np.hypot(*v[-1]) > 5:
            WHY['resid' if res.max() > RESA else 'far'] = WHY.get('resid' if res.max() > RESA else 'far', 0) + 1; WHY.setdefault('res_list', []).append(round(float(res.max()), 2)); continue
        posts.append(dict(P=P, n=len(t), res=float(res.max()), up=any(o[3] for _, o in t),
                          left=np.mean([o[1] for _, o in t], 0), right=np.mean([o[2] for _, o in t], 0), track=t))
    global TRK
    TRK = tracks
    WHY['lens'] = np.bincount([min(len(t), 30) for t in tracks]).tolist()
    return posts, idx, len(tracks)


def to_world(Pxy, anc_o, anc_w, dth):
    c, s = math.cos(dth), math.sin(dth)
    return (np.array([[c, -s], [s, c]]) @ (np.asarray(Pxy) - anc_o).T).T + anc_w


def match(Pw, anc, prior_xy=0.7, prior_th=25):
    """pairs of posts vs pairs of map corners -> SE2 (rotation about anc); votes = posts within INL of a corner"""
    near = np.where(np.hypot(*(MV - anc).T) < 6)[0]; M = MV[near]
    if len(Pw) < 2 or len(M) < 2:
        return None
    dM = np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1))
    hyps = []
    for a in range(len(Pw)):
        for b in range(len(Pw)):
            if a == b:
                continue
            dp = np.linalg.norm(Pw[a] - Pw[b])
            if dp < 0.2:
                continue
            ii, jj = np.where(np.abs(dM - dp) < 2 * INL)
            for p_, q_ in zip(ii, jj):
                if p_ == q_:
                    continue
                va, vm = Pw[b] - Pw[a], M[q_] - M[p_]
                th = math.atan2(vm[1], vm[0]) - math.atan2(va[1], va[0]); th = (th + math.pi) % (2 * math.pi) - math.pi
                if abs(math.degrees(th)) > prior_th:
                    continue
                c, s = math.cos(th), math.sin(th); Rm = np.array([[c, -s], [s, c]])
                t = M[p_] - Rm @ (Pw[a] - anc) - anc   # x' = anc + Rm (x - anc) + t
                if np.hypot(*t) > prior_xy:
                    continue
                X = (Rm @ (Pw - anc).T).T + anc + t
                dmin = np.hypot(*(X[:, None] - M[None]).transpose(2, 0, 1)).min(1)
                hyps.append(((dmin < INL).sum(), -np.mean(np.minimum(dmin, INL)), th, t[0], t[1]))
    if not hyps:
        return None
    hyps.sort(reverse=True)
    best = hyps[0]
    # best distinct rival: a hypothesis whose anchor correction differs by > 0.15 m or > 3 deg
    rival = next((h for h in hyps[1:] if np.hypot(h[3] - best[3], h[4] - best[4]) > 0.15 or abs(math.degrees(h[2] - best[2])) > 3), None)
    return best, rival


if __name__ == '__main__':
    rng = np.random.default_rng(int(os.environ.get('RSEED', '0')))
    draw = [int(x) for x in MYARGS[2:]]
    sel = draw if draw else list(range(WIN + 20, len(fr), int(os.environ.get('STEP', '200'))))
    out = []
    for i in sel:
        posts, idx, ntr = window_posts(i)
        Co, Ro = pose(fr[i][1] - LAT, 'odom'); Ct_, Rt_ = pose(fr[i][1] - LAT, 'truth')
        yo = math.atan2(Ro[1, 0], Ro[0, 0]); yt = math.atan2(Rt_[1, 0], Rt_[0, 0])
        # posts placed by the anchor's TRUE pose -> error of each post vs the nearest map corner (post quality)
        Pt = to_world([p['P'] for p in posts], Co[:2], Ct_[:2], yt - yo) if posts else np.zeros((0, 2))
        dtrue = np.hypot(*(Pt[:, None] - MV[None]).transpose(2, 0, 1)).min(1) if len(Pt) else np.array([])
        for dr in range(NDR):
            r_ = 0.5 * math.sqrt(rng.random()); a_ = rng.random() * 2 * math.pi
            drift = (r_ * math.cos(a_), r_ * math.sin(a_), math.radians(rng.uniform(-20, 20)))
            anc = Ct_[:2] + np.array(drift[:2])
            Pw = to_world([p['P'] for p in posts], Co[:2], anc, yt - yo + drift[2]) if posts else np.zeros((0, 2))
            m = match(Pw, anc)
            acc = m is not None and m[0][0] >= MINV and (m[1] is None or m[0][0] - m[1][0] >= 1)
            if acc:
                th, tx, ty = m[0][2], m[0][3], m[0][4]
                # corrected anchor: anc' = anc + t (rotation about anc); heading + th
                e_pos = float(np.hypot(*(anc + np.array([tx, ty]) - Ct_[:2]))); e_yaw = abs(math.degrees(wrap(math.degrees(drift[2] + th)) * math.pi / 180))
            else:
                e_pos, e_yaw = math.hypot(*drift[:2]), abs(math.degrees(drift[2]))
            out.append((fr[i][0], len(posts), int((dtrue < INL).sum()), math.hypot(*drift[:2]), abs(math.degrees(drift[2])), int(acc), e_pos, e_yaw,
                        m[0][0] if m else 0, (m[1][0] if m and m[1] else 0)))
            print(f'f{fr[i][0]}: tracks {ntr}, posts {len(posts)} (on a map corner at the true pose: {int((dtrue < INL).sum())}, err median {np.median(dtrue) if len(dtrue) else -1:.2f} m); '
                  f'drift {math.hypot(*drift[:2]):.2f} m {math.degrees(drift[2]):+.1f} -> {"ACCEPT" if acc else "reject"} after {e_pos:.2f} m {e_yaw:.1f} deg (votes {out[-1][8]}, rival {out[-1][9]})', flush=True)
        if draw:
            vis = cv2.imread(f'{CAM}/{fr[i][0]:05d}.jpg')
            C_, R_ = pose(fr[i][1] - LAT, 'odom')
            for p, dt_ in zip(posts, dtrue):
                f_, o = p['track'][-1]
                if f_ == len(idx) - 1:
                    e = o[5]; col = (0, 255, 0) if dt_ < INL else (0, 0, 255)
                    cv2.line(vis, (int(e[6][0] * e[1] + e[6][1]), e[1]), (int(e[6][0] * e[2] + e[6][1]), e[2]), col, 2)
                    cv2.putText(vis, f'{np.hypot(*(p["P"] - C_[:2])):.2f}', (int(e[5]) + 2, e[2] + 12), 0, 0.4, col, 1)
            # map corners visible at the true pose
            Ct2, Rt2 = Ct_, Rt_; h = math.degrees(math.atan2(Rt2[1, 0], Rt2[0, 0])); v = visible(Ct2, MV)
            dv = MV - Ct2[:2]; rel = wrap(np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) - h)
            for mm in np.where(v & (np.abs(rel) < HF))[0]:
                uv, f_ = project(Ct2, Rt2, np.array([[MV[mm, 0], MV[mm, 1], 0.0]]))
                if f_[0]:
                    cv2.circle(vis, (int(uv[0, 0]), int(uv[0, 1])), 5, (255, 0, 255), 2)
                    cv2.putText(vis, f'{np.hypot(*dv[mm]):.2f}', (int(uv[0, 0]) - 10, int(uv[0, 1]) + 16), 0, 0.4, (255, 0, 255), 1)
            cv2.imwrite(f'posts_s{MYARGS[1]}_f{fr[i][0]}.jpg', vis)
    A = np.array(out, float); np.save(f'posts_s{MYARGS[1]}{os.environ.get("TAG", "")}.npy', A)
    acc = A[:, 5] == 1; good = (A[:, 6] < 0.15) & (A[:, 7] < 3)
    print(f'ALL {len(A)} cases: posts/window median {np.median(A[:, 1]):.0f}, on a corner {np.median(A[:, 2]):.0f}; accepted {acc.mean() * 100:.0f}%, '
          f'accepted & corrected {np.mean(acc & good) * 100:.0f}%, accepted & wrong {np.mean(acc & ~good) * 100:.0f}%, worse than before {np.mean(A[:, 6] > A[:, 3] + 0.02) * 100:.0f}%')
