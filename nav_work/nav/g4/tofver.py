"""tofver.py SEED...: ToF confirmation of camera landmark candidates (step G: the camera proposes place + rough pose,
the ToF aligns). Per spin: the MCL-logged ToF obstacle points (mcl.zh, robot frame) of the run rows during the spin,
put in the odometry frame, centred on the spin's mean odometry position (axes = odometry heading, as lm2's landmarks).
For every pair with a camera hypothesis (lm2_pairs.npz cols 10-12: th, dx, dy; camera score >= 2): search
th0 +- 45 deg (2 deg) and d0 +- 1.0 m (0.1 m), then refine (0.5 deg, 2.5 cm); score f = share of the query's points
(subsampled, within 3 m of the stored spin's centre after the transform) within 5 cm of a stored spin's point.
Writes tofver.npz rows (seed, q, s, dist, cam_score, cam_second, f, heading_err_deg, pos_err_m, f_at_truth)."""
import sys, os, json, math, numpy as np, cv2
argv = sys.argv[1:]; sys.argv = ['lm.py']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lm.py')).read().split('rows = []')[0])
OVL = int(os.environ.get('OVL', '0')); MINO = int(os.environ.get('MINO', '40' if os.environ.get('OVL', '0') == '1' else '30'))
OVF = float(os.environ.get('OVF', '0.5'))
ONEDIR = int(os.environ.get('ONEDIR', '0'))  # 2026-11-28 step F: one direction lacks overlap -> score the other, flag col 10 (1 fwd, 2 rev)
RES = 0.025; HALF = 4.0; NG = int(2 * HALF / RES)
C = np.load('lm2_pairs.npz')['P']


def clouds(seed):
    CAM = CAMD(seed)
    walls_d = dict(frame_times(seed)); idx_all = [l.split()[0] for l in open(f'{CAM}/index.txt')]
    R = [json.loads(l) for l in open(LOGF(seed)) if l.startswith('{"d_odom')]
    R = [r for r in R if r.get(TKEY) is not None]
    rw = np.array([r[TKEY] for r in R])
    fr = frames(seed); sp = spins(fr); out = []
    fr_t = [walls_d[os.path.basename(f)[:-4]] for f, _, _ in fr]
    for a, b in sp:
        ks = np.where((rw >= fr_t[a]) & (rw <= fr_t[b]))[0]
        ctr = np.mean([R[k][ODOKEY][:2] for k in ks], 0)
        pts = []
        for k in ks:
            zh = (R[k].get('tofz') or {}).get('zh') if GDATA in ('2', '4') else (R[k]['mcl'].get('zh') if isinstance(R[k].get('mcl'), dict) else None)
            if not zh:
                continue
            o = R[k][ODOKEY]; c, s_ = math.cos(o[2]), math.sin(o[2])
            z = np.array(zh, float)
            pts.append(np.stack([o[0] + c * z[:, 0] - s_ * z[:, 1], o[1] + s_ * z[:, 0] + c * z[:, 1]], 1) - ctr)
        P = np.vstack(pts) if pts else np.zeros((0, 2))
        P = P[np.hypot(*P.T) < 3.0]
        # surfaces only: drop points with < 3 others within 5 cm (stray hits)
        if os.environ.get('DENOISE', '1') == '1' and len(P):
            g0 = np.zeros((NG, NG), np.float32)
            ij0 = np.clip(np.floor((P + HALF) / RES).astype(int), 0, NG - 1)
            np.add.at(g0, (ij0[:, 1], ij0[:, 0]), 1)
            cnt = cv2.filter2D(g0, -1, np.ones((5, 5), np.float32), borderType=cv2.BORDER_CONSTANT)
            P = P[cnt[ij0[:, 1], ij0[:, 0]] >= 4]
        off = float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
        pos = np.mean([fr[k][1][:2] for k in range(a, b + 1)], 0)
        # distance field of the stored spin
        g = np.zeros((NG, NG), np.uint8)
        ij = np.floor((P + HALF) / RES).astype(int); ok = (ij >= 0).all(1) & (ij < NG).all(1)
        g[ij[ok, 1], ij[ok, 0]] = 1
        df = cv2.distanceTransform((1 - g).astype(np.uint8), cv2.DIST_L2, 5) * RES
        # OVL: the farthest surface this spin saw per 2-deg bearing (what lies beyond it was never observed)
        rS = np.zeros(180)
        if len(P):
            bb = ((np.degrees(np.arctan2(P[:, 1], P[:, 0])) + 180) // 2).astype(int) % 180
            np.maximum.at(rS, bb, np.hypot(P[:, 0], P[:, 1]))
        out.append(dict(P=P, df=df, off=off, pos=pos, rS=rS, ctr=ctr, ab=(a, b), rows=(int(ks[0]), int(ks[-1])) if len(ks) else (0, 0)))
    return out


def fscore(Q, S, th, dx, dy, ret_ov=False):
    """th, dx, dy arrays (n,) -> share of Q's points near S's points, for each transform (ret_ov: also the overlap share)."""
    P = Q['P']
    if len(P) > 300:
        P = P[np.linspace(0, len(P) - 1, 300).astype(int)]
    c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
    X = c * P[:, 0] - s_ * P[:, 1] + dx[:, None]; Y = s_ * P[:, 0] + c * P[:, 1] + dy[:, None]
    inr = np.hypot(X, Y) < 3.0
    if OVL:   # count only the query points inside what the stored spin saw (not beyond its farthest surface)
        bb = ((np.degrees(np.arctan2(Y, X)) + 180) // 2).astype(int) % 180
        inr &= np.hypot(X, Y) <= S['rS'][bb] + 0.10
    i = np.clip(((X + HALF) / RES).astype(int), 0, NG - 1); j = np.clip(((Y + HALF) / RES).astype(int), 0, NG - 1)
    near = (S['df'][j, i] < 0.05) & inr
    f = near.sum(1) / np.maximum(inr.sum(1), MINO)
    if OVL:   # too small an overlap is no evidence
        f = np.where(inr.sum(1) >= OVF * len(P), f, 0.0)
    return (f, inr.sum(1) / len(P)) if ret_ov else f


def search(Q, S, th0, d0):
    T, DX, DY = np.meshgrid(th0 + np.radians(np.arange(-45, 46, 2)), d0[0] + np.arange(-1.0, 1.01, 0.1), d0[1] + np.arange(-1.0, 1.01, 0.1), indexing='ij')
    f = fscore(Q, S, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
    t1, x1, y1 = T.ravel()[k], DX.ravel()[k], DY.ravel()[k]
    T, DX, DY = np.meshgrid(t1 + np.radians(np.arange(-2, 2.01, 0.5)), x1 + np.arange(-0.1, 0.101, 0.025), y1 + np.arange(-0.1, 0.101, 0.025), indexing='ij')
    f = fscore(Q, S, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
    return float(f[k]), float(T.ravel()[k]), np.array([DX.ravel()[k], DY.ravel()[k]])


rows = []
for seed in map(int, argv):
    CL = clouds(seed)
    print(f's{seed}: ToF points per spin {[len(c["P"]) for c in CL]}')
    for r in C[C[:, 0] == seed]:
        _, q, s, dist, sc = r[:5]; q, s = int(q), int(s)
        if sc < 2 or np.isnan(r[10]):
            continue
        Q, S = CL[q], CL[s]
        f, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
        one = 0
        if ONEDIR and f == 0:  # no overlap q -> s anywhere near the camera hypothesis: search s -> q instead, then invert
            c_, s2 = math.cos(-r[10]), math.sin(-r[10]); d0i = -np.array([[c_, -s2], [s2, c_]]) @ np.array([r[11], r[12]])
            f2, th2, d2 = search(S, Q, -r[10], d0i)
            if f2 > 0:
                c_, s2 = math.cos(-th2), math.sin(-th2); f, th, d = f2, -th2, -np.array([[c_, -s2], [s2, c_]]) @ d2; one = 2
        if os.environ.get('BOTH', '1') == '1' and one == 0:  # also the stored spin's points into the query at the inverse transform
            c_, s2 = math.cos(-th), math.sin(-th); di = -np.array([[c_, -s2], [s2, c_]]) @ d
            fb, ovb = fscore(S, Q, np.array([-th]), np.array([di[0]]), np.array([di[1]]), ret_ov=True); fb, ovb = float(fb[0]), float(ovb[0])
            if ONEDIR and OVL and ovb < OVF:  # the reverse direction has too little overlap: keep the forward score, flagged
                one = 1
            else:
                f = min(f, fb) if OVL else max(f, fb)
        tth = Q['off'] - S['off']; c, s_ = math.cos(-S['off']), math.sin(-S['off'])
        dt = np.array([[c, -s_], [s_, c]]) @ (Q['pos'] - S['pos'])
        ft = float(fscore(Q, S, np.array([tth]), np.array([dt[0]]), np.array([dt[1]]))[0])
        rows.append((seed, q, s, dist, sc, r[8], f, math.degrees(wrap(th - tth)), float(np.hypot(*(d - dt))), ft, one))
np.savez(os.environ.get('OUT','tofver.npz'), P=np.array(rows, float))
P = np.array(rows, float)
for lo, hi in ((0, 1.0), (1.0, 1.5), (1.5, 99)):
    m = (P[:, 3] >= lo) & (P[:, 3] < hi)
    if m.any():
        print(f'pairs {lo}-{hi} m: {m.sum()}, f median {np.median(P[m, 6]):.2f} min {P[m, 6].min():.2f} max {P[m, 6].max():.2f}; '
              f'f at the true pose median {np.median(P[m, 9]):.2f}; heading err median {np.median(abs(P[m, 7])):.1f}, pos err median {np.median(P[m, 8]):.2f}')
