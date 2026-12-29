"""lmmap.py SEED: step G correction v3 (user OK 2026-11-28): the map side is the camera's own landmarks.
Mapping (first half of the run, frames < HALF): vertical edges (edgecache) tracked continuously (bearing +-ATR deg with the
mapping pose, one side colour < CTR, gaps <= 4); each track with >= MINOBS bearings, >= MINBASE m of travel and
>= MINSPR deg bearing spread is triangulated robustly (drop worst while any > RESA deg) with the SLAM pose (nav pose_h,
frame-aligned to the truth by one constant SE2) -> landmark (position, side colours); landmarks within MERGE m with a
matching side colour are merged.
Correction (second half): windows of WIN frames, tracks with odometry relative poses placed by the anchor's true pose +
drift; hypotheses from two tracks (coarse posts) vs two colour-compatible landmarks, least squares on all their
bearings; support = tracks with a colour-compatible landmark fitting >= FRAC of their bearings within TOLB.
Accept with >= MINT tracks and a margin >= MARG over the best distinct rival. Also reports the support at the TRUE
correction (repeatability: how many window tracks re-find a landmark)."""
import sys, os, math, json, numpy as np, cv2
MY4 = sys.argv[:]
sys.argv = [MY4[0], MY4[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0])


def wrap(x):
    return (x + 180) % 360 - 180


ATR = float(os.environ.get('ATR', '1.5')); CTR = float(os.environ.get('CTR', '18')); MINOBS = int(os.environ.get('MINOBS', '5'))
RESA = float(os.environ.get('RESA', '1.5')); MINBASE = float(os.environ.get('MINBASE', '0.3')); MINSPR = float(os.environ.get('MINSPR', '3'))
MERGE = float(os.environ.get('MERGE', '0.15')); WIN = int(os.environ.get('WIN', '30')); NDR = int(os.environ.get('NDR', '2'))
SPT = float(os.environ.get('SPT', '0.5')); TOLB = float(os.environ.get('TOLB', '1.2')); FRAC = float(os.environ.get('FRAC', '0.8'))
MINT = int(os.environ.get('MINT', '4')); MARG = int(os.environ.get('MARG', '2')); MAXH = int(os.environ.get('MAXH', '400'))
E = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/edges_s{MY4[1]}' + ('' if GD == '3' else f'_g{GD}') + '.npz')['E']
byf = [[] for _ in fr]
for row in E:
    byf[int(row[0])].append(row)
HALF = int(len(fr) * float(os.environ.get('HALFQ', '0.5')))

# SLAM pose: nav pose_h aligned to the truth frame by one constant SE2 (the frames differ by a fixed offset)
def fit_se2(a, b):
    ok = ~np.isnan(a).any(1); ma, mb = a[ok, :2].mean(0), b[ok, :2].mean(0); A = a[ok, :2] - ma; B = b[ok, :2] - mb
    th = math.atan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum())
    return th, ma, mb
ph = np.array([r['nav']['pose_h'][:3] if r.get('nav') and r['nav'].get('pose_h') else [np.nan] * 3 for r in R])
tt = np.array([r['truth'][:3] for r in R]); oo = np.array([r['odom'][:3] for r in R])
th_s, ma_s, mb_s = fit_se2(ph, tt); th_o, ma_o, mb_o = fit_se2(oo, tt)
for r, p_, o_ in zip(R, ph, oo):
    th, ma, mb, src = (th_s, ma_s, mb_s, p_) if not np.isnan(p_).any() else (th_o, ma_o, mb_o, o_)
    c, s = math.cos(th), math.sin(th)
    xy = np.array([[c, -s], [s, c]]) @ (src[:2] - ma) + mb
    # position from SLAM, heading from the IMU (odometry yaw + the constant frame turn): the SLAM heading is noisy
    # (gx4 s8: median 2.3, p90 5.6 deg vs IMU 0.8 deg constant)
    r['slam'] = [float(xy[0]), float(xy[1]), float(o_[2] + th_o) if int(os.environ.get('IMUYAW', '1')) else float(src[2] + th)]


UNIQ = int(os.environ.get('UNIQ', '1')); PRED = float(os.environ.get('PRED', '0.8'))


def frame_obs(k, key):
    C_, R_ = pose(fr[k][1] - LAT, key); h = math.degrees(math.atan2(R_[1, 0], R_[0, 0]))
    if UNIQ:   # repeated texture (curtain folds, stripes): an edge whose side-colour pair occurs >= 3 times in the frame
        rows_ = byf[k]; keep_ = []
        for e in rows_:
            same = sum(1 for g in rows_ if np.linalg.norm(g[2:5] - e[2:5]) < CTR and np.linalg.norm(g[5:8] - e[5:8]) < CTR)
            if same < 3:
                keep_.append(e)
        return [(wrap(float(e[1]) + h), e[2:5], e[5:8], bool(e[8]), C_[:2].copy(), e, k) for e in keep_]
    return [(wrap(float(e[1]) + h), e[2:5], e[5:8], bool(e[8]), C_[:2].copy(), e, k) for e in byf[k]]


PT = {}
KEEPF = float(os.environ.get('KEEPF', '0.8'))


def track(frames, key):
    obs = [frame_obs(k, key) for k in frames]
    tracks = []; live = []; PT.clear()
    for f, row in enumerate(obs):
        used = set(); nl = []
        for tid, lf in live:
            if f - lf > 4:
                continue
            last = tracks[tid][-1][1]; best = None
            for q, o in enumerate(row):
                if q in used:
                    continue
                da = abs(wrap(o[0] - last[0])); dc = min(np.linalg.norm(o[1] - last[1]), np.linalg.norm(o[2] - last[2]))
                if PRED and tid in PT and PT[tid] is not None:
                    v_ = PT[tid] - o[4]
                    if abs(wrap(math.degrees(math.atan2(v_[1], v_[0])) - o[0])) > PRED:
                        continue
                if da < ATR and dc < CTR:
                    sc_ = da / ATR + dc / CTR
                    if best is None or sc_ < best[0]:
                        best = (sc_, q)
            if best:
                used.add(best[1]); tracks[tid].append((f, row[best[1]])); nl.append((tid, f))
                if PRED and len(tracks[tid]) >= 6 and len(tracks[tid]) % 3 == 0:
                    Cs_ = np.array([o_[4] for _, o_ in tracks[tid]])
                    r_ = tri(np.array([o_[0] for _, o_ in tracks[tid]]), Cs_) if np.ptp(Cs_, 0).max() > 0.15 else None
                    PT[tid] = r_[0] if r_ is not None and np.abs(r_[1]).max() < RESA else PT.get(tid)
            else:
                nl.append((tid, lf))
        for q, o in enumerate(row):
            if q not in used:
                tracks.append([(f, o)]); nl.append((len(tracks) - 1, f))
        live = nl
    return [t for t in tracks if len(t) >= MINOBS]


def tri(az_deg, Cs):
    az = np.radians(az_deg); D = np.stack([np.cos(az), np.sin(az)], 1)
    A = np.zeros((2, 2)); b = np.zeros(2)
    for d_, c_ in zip(D, Cs):
        M_ = np.eye(2) - np.outer(d_, d_); A += M_; b += M_ @ c_
    if np.linalg.cond(A) > 1e6:
        return None
    P = np.linalg.solve(A, b); v = P - Cs
    if np.any((v * D).sum(1) <= 0.05):
        return None
    res = np.degrees([math.atan2(dd[0] * vv[1] - dd[1] * vv[0], vv @ dd) for vv, dd in zip(v, D)])
    return P, res


def robust_tri(t):
    az = np.array([o[0] for _, o in t]); Cs = np.array([o[4] for _, o in t]); keep = np.ones(len(t), bool)
    while keep.sum() >= max(MINOBS, KEEPF * len(t)):
        r = tri(az[keep], Cs[keep])
        if r is None:
            return None
        if np.abs(r[1]).max() <= RESA:
            return r[0], keep
        w = np.where(keep)[0][int(np.argmax(np.abs(r[1])))]; keep[w] = False
    return None


def color_ok(a, b):
    return min(np.linalg.norm(a[0] - b[0]), np.linalg.norm(a[1] - b[1])) < CTR


# ---------------- mapping ----------------
key_map = os.environ.get('MAPKEY', 'slam')
T = track(list(range(0, HALF)), key_map)
LM = []
BA = int(os.environ.get('BA', '1')); BAREJ = float(os.environ.get('BAREJ', '1.0')); SIGD = float(os.environ.get('SIGD', '1.5'))
if BA:
    # joint fit over the mapping half: landmark positions + one yaw offset per frame (bundle adjustment, alternating).
    # obs: (track id, frame index, bearing deg, camera xy); gauge: offsets pulled to 0 with sigma SIGD (vs ~0.3 deg bearings)
    TT = []
    for t in T:
        Cs = np.array([o[4] for _, o in t]); az = np.array([o[0] for _, o in t])
        if np.ptp(Cs, 0).max() < MINBASE and np.ptp(np.unwrap(np.radians(az))) < math.radians(MINSPR):
            continue
        TT.append(t)
    ob_t = np.concatenate([[j] * len(t) for j, t in enumerate(TT)]).astype(int)
    ob_f = np.array([o[6] for t in TT for _, o in t]); ob_a = np.array([o[0] for t in TT for _, o in t])
    ob_c = np.array([o[4] for t in TT for _, o in t]); use = np.ones(len(ob_t), bool)
    dlt = np.zeros(len(fr)); Pt = np.full((len(TT), 2), np.nan)
    lam = (0.3 / SIGD) ** 2
    for it in range(12):
        # landmarks given offsets
        for j in range(len(TT)):
            s_ = np.where((ob_t == j) & use)[0]
            if len(s_) < MINOBS:
                Pt[j] = np.nan; continue
            r = tri(ob_a[s_] + dlt[ob_f[s_]], ob_c[s_]); Pt[j] = r[0] if r is not None else np.nan
        ok = ~np.isnan(Pt[ob_t, 0])
        v = Pt[ob_t] - ob_c
        res = np.where(ok, wrap(np.degrees(np.arctan2(v[:, 1], v[:, 0])) - (ob_a + dlt[ob_f])), np.nan)
        # offsets given landmarks (mean residual per frame, shrunk to 0)
        g = ok & use
        sm = np.bincount(ob_f[g], weights=res[g], minlength=len(fr)); cn = np.bincount(ob_f[g], minlength=len(fr))
        dlt = dlt + sm / (cn + lam * np.maximum(cn, 1) + 1e-9) * (cn >= 2)
        if it >= 3:   # robust: drop observations missing by > BAREJ deg
            use = use & ~(ok & (np.abs(res) > BAREJ))
        print(f'  BA it {it}: landmarks {int((~np.isnan(Pt[:, 0])).sum())}, obs used {int(use.sum())}, |res| median {np.nanmedian(np.abs(res[g])):.3f} deg, offsets |median| {np.median(np.abs(dlt[cn >= 2])):.2f} p90 {np.percentile(np.abs(dlt[cn >= 2]), 90):.2f}', flush=True)
    for j, t in enumerate(TT):
        s_ = np.where(ob_t == j)[0]
        if np.isnan(Pt[j, 0]) or use[s_].mean() < KEEPF:
            continue
        LM.append(dict(P=Pt[j], L=np.mean([o[1] for _, o in t], 0), R=np.mean([o[2] for _, o in t], 0), n=int(use[s_].sum()),
                       up=any(o[3] for _, o in t)))
    DLT = dlt
else:
  for t in T:
    Cs = np.array([o[4] for _, o in t]); az = np.array([o[0] for _, o in t])
    if np.ptp(Cs, 0).max() < MINBASE and np.ptp(np.unwrap(np.radians(az))) < math.radians(MINSPR):
        continue
    r = robust_tri(t)
    if r is None:
        continue
    P, keep = r
    LM.append(dict(P=P, L=np.mean([o[1] for _, o in t], 0), R=np.mean([o[2] for _, o in t], 0), n=int(keep.sum()),
                   up=any(o[3] for _, o in t)))
# merge
merged = []
for l in sorted(LM, key=lambda l: -l['n']):
    for m in merged:
        if np.linalg.norm(m['P'] - l['P']) < MERGE and color_ok((m['L'], m['R']), (l['L'], l['R'])):
            w = m['n'] + l['n']; m['P'] = (m['P'] * m['n'] + l['P'] * l['n']) / w; m['n'] = w; m['k'] += 1; break
    else:
        l['k'] = 1; merged.append(l)
LMP = np.array([m['P'] for m in merged]); LMC = [(m['L'], m['R']) for m in merged]
# landmark sanity: distance to the nearest true obstacle cell
occ_xy = np.stack(np.where(occ), 1)[:, ::-1] * tres + np.array([tx0, ty0]) + tres / 2
dobs = np.array([np.hypot(*(occ_xy - p).T).min() for p in LMP]) if len(LMP) else np.array([])
print(f'mapping frames 0..{HALF}: tracks {len(T)}, landmarks {len(LM)} -> merged {len(merged)} (seen in >= 2 tracks: {sum(m["k"] >= 2 for m in merged)}); '
      f'distance to the nearest true obstacle: median {np.median(dobs):.3f} m, within 5 cm {np.mean(dobs < 0.05) * 100:.0f}%, within 10 cm {np.mean(dobs < 0.10) * 100:.0f}%', flush=True)
np.savez(f'lmmap_s{MY4[1]}{os.environ.get("TAG", "")}_map.npz', up=[m['up'] for m in merged], P=LMP, n=[m['n'] for m in merged], k=[m['k'] for m in merged], dobs=dobs)


if int(os.environ.get('PLOT', '0')):
    S = 4; img = np.where(occ[::-1], 80, 235).astype(np.uint8); img = cv2.cvtColor(cv2.resize(img, (occ.shape[1] * S // 2, occ.shape[0] * S // 2), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    def px(p): return (int((p[0] - tx0) / tres * S / 2), int((occ.shape[0] - (p[1] - ty0) / tres) * S / 2))
    tr_ = np.array([R[k]['truth'][:2] for k in range(0, len(R), 20) if R[k]['wall'] < fr[HALF][1]])
    for a, b in zip(tr_[:-1], tr_[1:]):
        cv2.line(img, px(a), px(b), (200, 160, 0), 1)
    for m in merged:
        cv2.circle(img, px(m['P']), 4 if m['k'] >= 2 else 3, (0, 160, 0) if m['up'] else (0, 0, 255), -1)
    cv2.imwrite(f'lmmap_s{MY4[1]}_{key_map}_top.png', img)
# ---------------- correction ----------------
def run_case(tr, anc, ptrue):
    near = np.where(np.hypot(*(LMP - anc).T) < 6)[0]; M = LMP[near]; MC = [LMC[q] for q in near]
    allowed = [[m for m in range(len(M)) if color_ok(tr[k][2], MC[m])] for k in range(len(tr))]

    def resid(p, k, m):
        th, tx, ty = p; c, s = math.cos(th), math.sin(th)
        X = (np.array([[c, -s], [s, c]]) @ (tr[k][0] - anc).T).T + anc + np.array([tx, ty])
        v = M[m] - X
        return wrap(np.degrees(np.arctan2(v[:, 1], v[:, 0])) - (tr[k][1] + math.degrees(th)))

    def support(p):
        n_t = n_b = 0
        for k in range(len(tr)):
            best = 0
            for m in allowed[k]:
                f = np.mean(np.abs(resid(p, k, m)) < TOLB)
                best = max(best, f)
            if best >= FRAC:
                n_t += 1; n_b += int(best * len(tr[k][1]))
        return n_t, n_b
    oracle = support(ptrue)
    Pc = []
    for k in range(len(tr)):
        r = tri(tr[k][1], tr[k][0]); Pc.append(r[0] if r is not None and np.hypot(*(r[0] - tr[k][0][-1])) < 6 else None)
    withp = [k for k in range(len(tr)) if Pc[k] is not None]
    hyps = []
    for ia, a in enumerate(withp):
        for b in withp[ia + 1:]:
            dp = np.linalg.norm(Pc[a] - Pc[b])
            for p_ in allowed[a]:
                if np.linalg.norm(M[p_] - Pc[a]) > 1.5:
                    continue
                for q_ in allowed[b]:
                    if q_ == p_ or np.linalg.norm(M[q_] - Pc[b]) > 1.5 or abs(np.linalg.norm(M[q_] - M[p_]) - dp) > SPT:
                        continue
                    va, vm = Pc[b] - Pc[a], M[q_] - M[p_]
                    th = (math.atan2(vm[1], vm[0]) - math.atan2(va[1], va[0]) + math.pi) % (2 * math.pi) - math.pi
                    if abs(math.degrees(th)) > 25:
                        continue
                    c, s = math.cos(th), math.sin(th); t0 = M[p_] - np.array([[c, -s], [s, c]]) @ (Pc[a] - anc) - anc
                    hyps.append((np.array([th, *t0]), a, p_, b, q_))
    out = []
    for p0, a, p_, b, q_ in hyps[:MAXH * 4]:
        p = p0.copy()
        for it in range(6):
            r = np.r_[resid(p, a, p_), resid(p, b, q_)]
            J = np.stack([(np.r_[resid(p + e, a, p_), resid(p + e, b, q_)] - r) / 1e-4 for e in np.eye(3) * 1e-4], 1)
            p = p - np.linalg.lstsq(J, r, rcond=None)[0]
        r = np.r_[resid(p, a, p_), resid(p, b, q_)]
        if np.mean(np.abs(r) < TOLB) >= FRAC and np.hypot(p[1], p[2]) <= 0.8 and abs(math.degrees(p[0])) <= 25:
            out.append(p)
    uniq = []
    for p in out:
        if all(np.hypot(p[1] - u[1], p[2] - u[2]) > 0.05 or abs(math.degrees(p[0] - u[0])) > 1 for u in uniq):
            uniq.append(p)
    scored = sorted(((support(p), p) for p in uniq[:MAXH]), key=lambda x: x[0], reverse=True)
    if not scored:
        return None, None, len(hyps), oracle
    best = scored[0]
    rival = next((x for x in scored[1:] if np.hypot(x[1][1] - best[1][1], x[1][2] - best[1][2]) > 0.15 or abs(math.degrees(x[1][0] - best[1][0])) > 3), None)
    return best, rival, len(hyps), oracle


rng = np.random.default_rng(int(os.environ.get('RSEED', '0')))
res = []
for i in range(HALF + WIN, len(fr), int(os.environ.get('STEP', '200'))):
    frames = list(range(i - WIN + 1, i + 1)); trk = track(frames, 'odom')
    Co, Ro = pose(fr[i][1] - LAT, 'odom'); Ct_, Rt_ = pose(fr[i][1] - LAT, 'truth')
    yo = math.atan2(Ro[1, 0], Ro[0, 0]); yt = math.atan2(Rt_[1, 0], Rt_[0, 0])
    for dr in range(NDR):
        r_ = 0.5 * math.sqrt(rng.random()); a_ = rng.random() * 2 * math.pi
        drift = (r_ * math.cos(a_), r_ * math.sin(a_), math.radians(rng.uniform(-20, 20)))
        anc = Ct_[:2] + np.array(drift[:2]); dth = yt - yo + drift[2]; c, s = math.cos(dth), math.sin(dth)
        tr = [((np.array([[c, -s], [s, c]]) @ (np.array([o[4] for _, o in t]) - Co[:2]).T).T + anc,
               np.array([wrap(o[0] + math.degrees(dth)) for _, o in t]),
               (np.mean([o[1] for _, o in t], 0), np.mean([o[2] for _, o in t], 0))) for t in trk]
        best, rival, nh, oracle = run_case(tr, anc, np.array([-drift[2], -drift[0], -drift[1]]))
        acc = best is not None and best[0][0] >= MINT and (rival is None or best[0][0] - rival[0][0] >= MARG)
        if acc:
            th, tx, ty = best[1]; e_pos = float(np.hypot(*(anc + np.array([tx, ty]) - Ct_[:2]))); e_yaw = abs(wrap(math.degrees(drift[2] + th)))
        else:
            e_pos, e_yaw = math.hypot(*drift[:2]), abs(math.degrees(drift[2]))
        res.append((fr[i][0], len(trk), math.hypot(*drift[:2]), abs(math.degrees(drift[2])), int(acc), e_pos, e_yaw,
                    best[0][0] if best else 0, rival[0][0] if rival else 0, oracle[0]))
        print(f'f{fr[i][0]}: tracks {len(trk)}, hyps {nh}; drift {math.hypot(*drift[:2]):.2f} m {math.degrees(drift[2]):+.1f} -> {"ACCEPT" if acc else "reject"} '
              f'after {e_pos:.2f} m {e_yaw:.1f} deg (support {res[-1][7]}, rival {res[-1][8]}, at the true correction {oracle[0]})', flush=True)
A = np.array(res, float); np.save(f'lmmap_s{MY4[1]}{os.environ.get("TAG", "")}.npy', A)
acc = A[:, 4] == 1; good = (A[:, 5] < 0.15) & (A[:, 6] < 3)
print(f'ALL {len(A)}: re-found at the true correction: median {np.median(A[:, 9]):.0f} of {np.median(A[:, 1]):.0f} tracks; accepted {acc.mean() * 100:.0f}%, '
      f'accepted & corrected {np.mean(acc & good) * 100:.0f}%, accepted & wrong {np.mean(acc & ~good) * 100:.0f}%, worse than before {np.mean(A[:, 5] > A[:, 2] + 0.02) * 100:.0f}%')
