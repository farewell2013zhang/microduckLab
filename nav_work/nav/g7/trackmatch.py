"""trackmatch.py SEED: step G correction v2 (user OK 2026-11-28): tracks give identity, bearings give precision.
 - tracks of vertical edges through the window (posts.py tracking); coarse 2D position (posts, loose) only proposes;
 - hypothesis = two tracks assigned to two map corners whose spacing agrees with the coarse posts (within SPT m);
   the SE2 correction (about the anchor) is solved by least squares on ALL bearings of both tracks;
 - verification: another track supports it if some visible map corner fits >= FRAC of its bearings within TOLB deg;
   score = supported bearings; accept only with >= MINT supporting tracks and a margin over the best distinct rival
   (> 0.15 m or > 3 deg away) of >= MARG tracks; otherwise no correction."""
import sys, os, math, numpy as np, cv2
MY2 = sys.argv[:]
sys.argv = [MY2[0], MY2[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/posts.py').read().split("\nif __name__ == '__main__':")[0])
SPT = float(os.environ.get('SPT', '0.5')); TOLB = float(os.environ.get('TOLB', '1.2')); FRAC = float(os.environ.get('FRAC', '0.8'))
MINT = int(os.environ.get('MINT', '4')); MARG = int(os.environ.get('MARG', '2')); MAXH = int(os.environ.get('MAXH', '400'))


def coarse(t):
    az = np.radians([o[0] for _, o in t]); Cs = np.array([o[4] for _, o in t]); D = np.stack([np.cos(az), np.sin(az)], 1)
    A = sum(np.eye(2) - np.outer(d, d) for d in D); b = sum((np.eye(2) - np.outer(d, d)) @ c for d, c in zip(D, Cs))
    if np.linalg.cond(A) > 1e6:
        return None
    P = np.linalg.solve(A, b)
    return P if np.all(((P - Cs) * D).sum(1) > 0.05) and np.hypot(*(P - Cs[-1])) < 6 else None


def run_case(tr, anc, dth0, ptrue=None):
    """tr: tracks as (positions (n,2) in the est world, bearings deg (n,) in the est world); returns best, rival"""
    near = np.where(np.hypot(*(MV - anc).T) < 6)[0]; M = MV[near]
    vis = visible(np.array([anc[0], anc[1], 0.2]), M)   # visibility from the anchor (est), loose
    P = [coarse_est(t) for t in tr]  # coarse_est: global defined below
    withp = [k for k in range(len(tr)) if P[k] is not None]

    def resid(p, k, m):
        th, tx, ty = p; c, s = math.cos(th), math.sin(th)
        X = (np.array([[c, -s], [s, c]]) @ (tr[k][0] - anc).T).T + anc + np.array([tx, ty])
        v = M[m] - X
        return wrap(np.degrees(np.arctan2(v[:, 1], v[:, 0])) - (tr[k][1] + math.degrees(th)))

    def support(p):
        n_t = 0; n_b = 0; used = []
        for k in range(len(tr)):
            best = None
            for m in np.where(vis)[0]:
                r = resid(p, k, m); f = np.mean(np.abs(r) < TOLB)
                if f >= FRAC and (best is None or f > best[0]):
                    best = (f, m)
            if best:
                n_t += 1; n_b += int(best[0] * len(tr[k][1])); used.append((k, best[1]))
        return n_t, n_b, used
    global ORACLE
    ORACLE = support(ptrue) if ptrue is not None else None
    hyps = []
    for ia, a in enumerate(withp):
        for b in withp[ia + 1:]:
            dp = np.linalg.norm(P[a] - P[b])
            for p_ in range(len(M)):
                if np.linalg.norm(M[p_] - P[a]) > 1.5:
                    continue
                for q_ in range(len(M)):
                    if q_ == p_ or np.linalg.norm(M[q_] - P[b]) > 1.5 or abs(np.linalg.norm(M[q_] - M[p_]) - dp) > SPT:
                        continue
                    # initial: align the post pair to the corner pair
                    va, vm = P[b] - P[a], M[q_] - M[p_]
                    th = math.atan2(vm[1], vm[0]) - math.atan2(va[1], va[0]); th = (th + math.pi) % (2 * math.pi) - math.pi
                    if abs(math.degrees(th)) > 25:
                        continue
                    c, s = math.cos(th), math.sin(th); t0 = M[p_] - np.array([[c, -s], [s, c]]) @ (P[a] - anc) - anc
                    hyps.append((np.array([th, *t0]), a, p_, b, q_))
    out = []
    for p0, a, p_, b, q_ in hyps[:MAXH * 4]:
        p = p0.copy()
        for it in range(6):   # Gauss-Newton on the bearings of both tracks
            r = np.r_[resid(p, a, p_), resid(p, b, q_)]
            J = np.stack([(np.r_[resid(p + e, a, p_), resid(p + e, b, q_)] - r) / 1e-4 for e in np.eye(3) * 1e-4], 1)
            p = p - np.linalg.lstsq(J, r, rcond=None)[0]
        r = np.r_[resid(p, a, p_), resid(p, b, q_)]
        if np.mean(np.abs(r) < TOLB) < FRAC or np.hypot(p[1], p[2]) > 0.8 or abs(math.degrees(p[0])) > 25:
            continue
        out.append(p)
    # dedupe hypotheses (within 5 cm / 1 deg), then verify
    uniq = []
    for p in out:
        if all(np.hypot(p[1] - u[1], p[2] - u[2]) > 0.05 or abs(math.degrees(p[0] - u[0])) > 1 for u in uniq):
            uniq.append(p)
    scored = sorted(((support(p), p) for p in uniq[:MAXH]), key=lambda x: (x[0][0], x[0][1]), reverse=True)
    if not scored:
        return None, None, len(hyps)
    best = scored[0]
    rival = next((x for x in scored[1:] if np.hypot(x[1][1] - best[1][1], x[1][2] - best[1][2]) > 0.15 or abs(math.degrees(x[1][0] - best[1][0])) > 3), None)
    return best, rival, len(hyps)


if __name__ == '__main__':
    rng = np.random.default_rng(int(os.environ.get('RSEED', '0')))
    sel = list(range(WIN + 20, len(fr), int(os.environ.get('STEP', '200'))))
    res = []
    for i in sel:
        posts, idx, ntr = window_posts(i)
        trk = [t for t in TRK if len(t) >= MINOBS]
        Co, Ro = pose(fr[i][1] - LAT, 'odom'); Ct_, Rt_ = pose(fr[i][1] - LAT, 'truth')
        yo = math.atan2(Ro[1, 0], Ro[0, 0]); yt = math.atan2(Rt_[1, 0], Rt_[0, 0])
        for dr in range(NDR):
            r_ = 0.5 * math.sqrt(rng.random()); a_ = rng.random() * 2 * math.pi
            drift = (r_ * math.cos(a_), r_ * math.sin(a_), math.radians(rng.uniform(-20, 20)))
            anc = Ct_[:2] + np.array(drift[:2]); dth = yt - yo + drift[2]
            tr = [(to_world(np.array([o[4] for _, o in t]), Co[:2], anc, dth), np.array([wrap(o[0] + math.degrees(dth)) for _, o in t])) for t in trk]

            def coarse_est(t):
                az = np.radians(t[1]); Cs = t[0]; D = np.stack([np.cos(az), np.sin(az)], 1)
                A = sum(np.eye(2) - np.outer(d, d) for d in D); b = sum((np.eye(2) - np.outer(d, d)) @ c for d, c in zip(D, Cs))
                if np.linalg.cond(A) > 1e6:
                    return None
                P = np.linalg.solve(A, b)
                return P if np.all(((P - Cs) * D).sum(1) > 0.05) and np.hypot(*(P - Cs[-1])) < 6 else None
            best, rival, nh = run_case(tr, anc, dth, np.array([-drift[2], -drift[0], -drift[1]]))
            acc = best is not None and best[0][0] >= MINT and (rival is None or best[0][0] - rival[0][0] >= MARG)
            if acc:
                th, tx, ty = best[1]
                e_pos = float(np.hypot(*(anc + np.array([tx, ty]) - Ct_[:2]))); e_yaw = abs(wrap(math.degrees(drift[2] + th)))
            else:
                e_pos, e_yaw = math.hypot(*drift[:2]), abs(math.degrees(drift[2]))
            # oracle: support at the true correction
            tru = None
            res.append((fr[i][0], len(trk), math.hypot(*drift[:2]), abs(math.degrees(drift[2])), int(acc), e_pos, e_yaw,
                        best[0][0] if best else 0, rival[0][0] if rival else 0, nh))
            print(f'f{fr[i][0]}: tracks {len(trk)}, hyps {nh}; drift {math.hypot(*drift[:2]):.2f} m {math.degrees(drift[2]):+.1f} -> '
                  f'{"ACCEPT" if acc else "reject"} after {e_pos:.2f} m {e_yaw:.1f} deg (support {res[-1][7]} tracks, rival {res[-1][8]}; at the true correction {ORACLE[0]} tracks {ORACLE[1]} bearings; best {best[0][1] if best else 0} bearings)', flush=True)
    A = np.array(res, float); np.save(f'trackmatch_s{MY2[1]}{os.environ.get("TAG", "")}.npy', A)
    acc = A[:, 4] == 1; good = (A[:, 5] < 0.15) & (A[:, 6] < 3)
    print(f'ALL {len(A)}: accepted {acc.mean() * 100:.0f}%, accepted & corrected {np.mean(acc & good) * 100:.0f}%, accepted & wrong {np.mean(acc & ~good) * 100:.0f}%, '
          f'worse than before {np.mean(A[:, 5] > A[:, 2] + 0.02) * 100:.0f}%')
