"""tofmap.py SEED...: ToF confirmation of camera candidates against the MAP built from all other ToF data (user OK
2026-11-28), instead of one stored spin's cloud (tofver.py).
Map: ToF obstacle hits (tofz.zh) of every log row except those within EXCL s of the query spin, put in the world with the
SLAM pose (nav pose_h position, IMU heading; one constant SE2 aligns the SLAM frame to the truth frame for scoring only),
denoised (>= 4 hits within 5 cm), as a distance field (2.5 cm).
Query: its spin's ToF hits in its own odometry frame, centred (as tofver). Candidate: lm2 hypothesis (rotation, shift into
the stored spin's frame) -> world through the stored spin's SLAM centre and IMU heading. Search +-45 deg / +-1 m, refine;
f = share of the query points (within 3 m) within 5 cm of a map hit. Writes OUT rows like tofver.npz:
(seed, q, s, dist, cam, cam_second, f, heading_err_deg, pos_err_m, f_at_truth)."""
import sys, os, json, math, numpy as np, cv2
argv = sys.argv[1:]; sys.argv = ['lm.py']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lm.py')).read().split('rows = []')[0])
LO = float(os.environ.get('LO', '0.5')); RES = 0.025; EXCL = float(os.environ.get('EXCL', '20')); TOLF = float(os.environ.get('TOLF', '0.05'))
C = np.load('lm2_pairs.npz')['P']


def fit_se2(a, b):
    ok = ~np.isnan(a).any(1); ma, mb = a[ok, :2].mean(0), b[ok, :2].mean(0); A = a[ok, :2] - ma; B = b[ok, :2] - mb
    th = math.atan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
    return th, ma, mb


rows = []
for seed in map(int, argv):
    R = [json.loads(l) for l in open(LOGF(seed)) if l.startswith('{"d_odom')]
    R = [r for r in R if r.get(TKEY) is not None]
    rt = np.array([r[TKEY] for r in R])
    ph = np.array([r['nav']['pose_h'][:3] if r.get('nav') and r['nav'].get('pose_h') else [np.nan] * 3 for r in R])
    tt = np.array([r['truth'][:3] for r in R]); oo = np.array([r['odom'][:3] for r in R])
    th_s, ma_s, mb_s = fit_se2(ph, tt); th_o, ma_o, mb_o = fit_se2(oo, tt)
    # SLAM pose in the truth frame: position from pose_h (odometry where missing), heading = IMU (odometry yaw) + th_o
    SL = np.zeros((len(R), 3))
    for k in range(len(R)):
        src, th, ma, mb = (ph[k], th_s, ma_s, mb_s) if not np.isnan(ph[k]).any() else (oo[k], th_o, ma_o, mb_o)
        c, s_ = math.cos(th), math.sin(th); SL[k, :2] = np.array([[c, -s_], [s_, c]]) @ (src[:2] - ma) + mb
        SL[k, 2] = oo[k, 2] + th_o
    # world hits per row (SLAM pose) and the sensor positions; floor points (zf) as known free floor
    HW = []; FW = []; SW = []
    for k, r in enumerate(R):
        c, s_ = math.cos(SL[k, 2]), math.sin(SL[k, 2]); SW.append(SL[k, :2].copy())
        for key_, dst in (('zh', HW), ('zf', FW)):
            zz = (r.get('tofz') or {}).get(key_)
            if not zz:
                dst.append(np.zeros((0, 2))); continue
            z = np.array(zz, float)
            dst.append(np.stack([SL[k, 0] + c * z[:, 0] - s_ * z[:, 1], SL[k, 1] + s_ * z[:, 0] + c * z[:, 1]], 1))
    allp = np.vstack([h for h in HW if len(h)]); X0, Y0 = allp.min(0) - 1.0; X1, Y1 = allp.max(0) + 1.0
    NX, NY = int((X1 - X0) / RES) + 1, int((Y1 - Y0) / RES) + 1
    fr = frames(seed); sp = spins(fr); ft = dict(frame_times(seed))
    fr_t = [ft[os.path.basename(f)[:-4]] for f, _, _ in fr]
    # spins: query clouds (odometry frame, centred) and the spin's SLAM centre / heading offset, truth centre / offset
    SP = []
    for a, b in sp:
        ks = np.where((rt >= fr_t[a]) & (rt <= fr_t[b]))[0]
        ctr = np.mean(oo[ks, :2], 0); pts = []
        for k in ks:
            zh = (R[k].get('tofz') or {}).get('zh')
            if not zh:
                continue
            o = oo[k]; c, s_ = math.cos(o[2]), math.sin(o[2]); z = np.array(zh, float)
            pts.append(np.stack([o[0] + c * z[:, 0] - s_ * z[:, 1], o[1] + s_ * z[:, 0] + c * z[:, 1]], 1) - ctr)
        P = np.vstack(pts) if pts else np.zeros((0, 2)); P = P[np.hypot(*P.T) < 3.0]
        offs = lambda A_: float(np.angle(np.mean(np.exp(1j * (A_[ks, 2] - oo[ks, 2])))))
        SP.append(dict(P=P, t0=rt[ks[0]] if len(ks) else fr_t[a], t1=rt[ks[-1]] if len(ks) else fr_t[b], ctr=ctr,
                       sl_c=SL[ks, :2].mean(0) if len(ks) else None, sl_o=offs(SL) if len(ks) else 0.0,
                       tr_c=tt[ks, :2].mean(0) if len(ks) else None, tr_o=offs(tt) if len(ks) else 0.0, ks=ks))
    print(f's{seed}: {len(SP)} spins, query points {[len(s["P"]) for s in SP]}', flush=True)
    cache = {}

    def mapfield(q):
        if q in cache:
            return cache[q]
        Q = SP[q]; keep = (rt < Q['t0'] - EXCL) | (rt > Q['t1'] + EXCL)
        P = np.vstack([HW[k] for k in np.where(keep)[0] if len(HW[k])])
        # occupancy by evidence (log-odds style): a hit cell +1, a cell a ray passed through (to a hit, stopping 5 cm
        # short, or to a floor point) -LO; occupied if the score > 0 with >= 2 hits; free if the score < 0
        hit = np.zeros((NY, NX), np.float32); pas = np.zeros((NY, NX), np.float32)
        ij = np.clip(((P - [X0, Y0]) / RES).astype(int), 0, [NX - 1, NY - 1]); np.add.at(hit, (ij[:, 1], ij[:, 0]), 1)
        tmp = np.zeros((NY, NX), np.uint8)
        for k in np.where(keep)[0]:
            tmp[:] = 0; o = ((SW[k] - [X0, Y0]) / RES).astype(int)
            for src_, short in ((HW[k], 0.05), (FW[k], 0.0)):
                for pt in src_:
                    v = pt - SW[k]; L_ = np.hypot(*v)
                    if L_ <= short + 0.02:
                        continue
                    e = (((SW[k] + v * (L_ - short) / L_) - [X0, Y0]) / RES).astype(int)
                    cv2.line(tmp, (int(o[0]), int(o[1])), (int(e[0]), int(e[1])), 1, 1)
            pas += tmp
        sc_ = hit - LO * pas
        g = ((sc_ > 0) & (hit >= 2)).astype(np.uint8)
        df = cv2.distanceTransform((1 - g).astype(np.uint8), cv2.DIST_L2, 5) * RES
        free = (sc_ < 0) & (df > 0.05)
        cache.clear(); cache[q] = (df, free)
        return cache[q]

    def fscore(P, dff, th, x, y):
        df, free = dff
        if len(P) > 300:
            P = P[np.linspace(0, len(P) - 1, 300).astype(int)]
        c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
        X = c * P[:, 0] - s_ * P[:, 1] + x[:, None]; Y = s_ * P[:, 0] + c * P[:, 1] + y[:, None]
        i = ((X - X0) / RES).astype(int); j = ((Y - Y0) / RES).astype(int)
        inb = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
        jj, ii = np.clip(j, 0, NY - 1), np.clip(i, 0, NX - 1)
        d = np.where(inb, df[jj, ii], 9)
        near = (d < TOLF).sum(1); conf = (inb & free[jj, ii]).sum(1)
        return near / np.maximum(near + conf, 30)

    for r in C[C[:, 0] == seed]:
        _, q, s, dist, sc = r[:5]; q, s = int(q), int(s)
        if sc < 2 or np.isnan(r[10]) or SP[q]['sl_c'] is None or SP[s]['sl_c'] is None or len(SP[q]['P']) < 30:
            continue
        df = mapfield(q); Q, S = SP[q], SP[s]
        # hypothesis: query frame -> stored frame (r[10] rotation, r[11:13] shift) -> world via S's SLAM centre / heading
        th0 = r[10] + S['sl_o']; c, s_ = math.cos(S['sl_o']), math.sin(S['sl_o'])
        p0 = np.array([[c, -s_], [s_, c]]) @ np.array([r[11], r[12]]) + S['sl_c']
        T, DX, DY = np.meshgrid(th0 + np.radians(np.arange(-45, 46, 2)), p0[0] + np.arange(-1.0, 1.01, 0.1), p0[1] + np.arange(-1.0, 1.01, 0.1), indexing='ij')
        f = fscore(Q['P'], df, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
        t1, x1, y1 = T.ravel()[k], DX.ravel()[k], DY.ravel()[k]
        T, DX, DY = np.meshgrid(t1 + np.radians(np.arange(-2, 2.01, 0.5)), x1 + np.arange(-0.1, 0.101, 0.025), y1 + np.arange(-0.1, 0.101, 0.025), indexing='ij')
        f = fscore(Q['P'], df, T.ravel(), DX.ravel(), DY.ravel()); k = int(np.argmax(f))
        th, x, y = T.ravel()[k], DX.ravel()[k], DY.ravel()[k]
        # truth: query frame -> world: rotation tr_o, centre tr_c (odometry-centred cloud => world centre = truth centre)
        ft_ = float(fscore(Q['P'], df, np.array([Q['tr_o']]), np.array([Q['tr_c'][0]]), np.array([Q['tr_c'][1]]))[0])
        rows.append((seed, q, s, dist, sc, r[8], float(f[k]), math.degrees(wrap(th - Q['tr_o'])), float(np.hypot(x - Q['tr_c'][0], y - Q['tr_c'][1])), ft_))
P = np.array(rows, float); np.savez(os.environ.get('OUT', 'tofmap.npz'), P=P)
for lo, hi in ((0, 1.0), (1.0, 1.5), (1.5, 99)):
    m = (P[:, 3] >= lo) & (P[:, 3] < hi)
    if m.any():
        print(f'pairs {lo}-{hi} m: {m.sum()}, f median {np.median(P[m, 6]):.2f} min {P[m, 6].min():.2f} max {P[m, 6].max():.2f}; f at the true pose median {np.median(P[m, 9]):.2f}; '
              f'heading err median {np.median(abs(P[m, 7])):.1f}, pos err median {np.median(P[m, 8]):.2f}')
