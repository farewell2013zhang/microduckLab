"""t43b/res43b.py: T43b task 1 - source of the 1-5 px residual after camera compensation with the TRUE pose (twin NEW 12).
Matches: Shi-Tomasi corners in frame j = i-L, LK to frame i (full res, forward-backward <= 0.3 px), points inside the truth mover box
dropped. Residual per match = distance of the observed point to the still-point segment (inverse depth 0 .. 1/0.25 m) predicted by a
pose pair; per pair the median. Pose variants: true (Rt/Ct, cubic spline of 60-120 ms truth reads), sensor (Rr/Cr), true with the best
common time offset tau (pose slerp between neighbour frames, -1..+1 frame), true with best per-frame offsets (tau_i, tau_j independent),
true + free 3-DOF rotation fit (upper bound of any pose fix), true with focal scale fit. Split by both frames 'exact' (a truth read at
the render time) or not. Out res/res43b.npz + res/res43b.txt (summary)."""
import sys, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); import ana43 as A
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]]); Ki = np.linalg.inv(K)
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 40
LAGS = (1, 2, 5, 10, 15)


def seg_res(pj, pi, Rcj, t, Kc=K):
    """pj, pi (n,2); still point of past pixel pj seen now: proj(K (Rcj K^-1 pj / rho... )) for inverse depth 0..4 -> distance to segment"""
    Kci = np.linalg.inv(Kc)
    h = np.c_[pj, np.ones(len(pj))] @ Kci.T @ Rcj.T
    a = h[:, :2] / h[:, 2:3]
    hb = h + 4.0 * t[None]
    b = np.where(hb[:, 2:3] > 0.05, hb[:, :2] / np.maximum(hb[:, 2:3], 0.05), a)
    a = a @ Kc[:2, :2].T + Kc[:2, 2]; b = b @ Kc[:2, :2].T + Kc[:2, 2]
    d = b - a; L2 = (d * d).sum(1); s = np.clip(((pi - a) * d).sum(1) / np.maximum(L2, 1e-9), 0, 1)
    e = pi - (a + s[:, None] * d); return np.sqrt((e * e).sum(1))


def rel(R, C, i, j):
    return R[i].T @ R[j], R[i].T @ (C[j] - C[i])


def pose_at(R, C, k, tau):
    """pose of frame k shifted by tau frames (slerp/linear between neighbours)"""
    k0 = int(np.floor(k + tau)); f = k + tau - k0; k0 = max(0, min(len(R) - 2, k0))
    w = cv2.Rodrigues(R[k0].T @ R[k0 + 1])[0]; rr = R[k0] @ cv2.Rodrigues(w * f)[0]
    return rr, C[k0] * (1 - f) + C[k0 + 1] * f


def cdesc(f, x=None, h=0.004):
    """coordinate descent with shrinking steps (rad), no scipy in this venv"""
    x = np.zeros(3) if x is None else x; fx = f(x)
    while h > 2e-5:
        imp = False
        for k in range(3):
            for sg in (1, -1):
                y = x.copy(); y[k] += sg * h; fy = f(y)
                if fy < fx: x, fx, imp = y, fy, True; break
        if not imp: h *= 0.5
    return x, fx


rows = []
for tag in A.tags('new'):
    r = np.load(f'{N}/t19/res/rs_{tag}.npz'); Rt, Ct, Rr, Cr = r['Rt_cv'], r['Ct'], r['Rr_cv'], r['Cr']
    ex = np.load(f'{N}/t19/res/fkr_{tag}_c0.npz')['exact'].astype(bool)
    T = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); st = T['sim_t']; n = len(Rt)
    rate = A.rate(tag, n)
    for i in range(20, n - 2, STEP):
        gi = cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg', cv2.IMREAD_GRAYSCALE)
        if gi is None: continue
        bx = None if np.isnan(T['x0'][i]) else (T['x0'][i], T['y0'][i], T['x1'][i], T['y1'][i])
        for L in LAGS:
            j = i - L
            if abs((st[i] - st[j]) - 0.06 * L) > 0.02: continue
            gj = cv2.imread(f'{N}/t9/runs/{tag}_frames/{j:06d}.jpg', cv2.IMREAD_GRAYSCALE)
            p0 = cv2.goodFeaturesToTrack(gj, 300, 0.01, 8)
            if p0 is None or len(p0) < 30: continue
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(gj, gi, p0, None, winSize=(21, 21), maxLevel=3)
            pb, s2, _ = cv2.calcOpticalFlowPyrLK(gi, gj, p1, None, winSize=(21, 21), maxLevel=3)
            ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 0.3)
            pj, pi = p0[ok, 0].astype(float), p1[ok, 0].astype(float)
            if bx is not None:
                m = (pi[:, 0] > bx[0] - 15) & (pi[:, 0] < bx[2] + 15) & (pi[:, 1] > bx[1] - 15) & (pi[:, 1] < bx[3] + 15)
                pj, pi = pj[~m], pi[~m]
            if len(pj) < 25: continue
            Rcj, tt = rel(Rt, Ct, i, j); ang = np.degrees(np.linalg.norm(cv2.Rodrigues(Rcj)[0])); tn = float(np.linalg.norm(Ct[i] - Ct[j]))
            e_true = np.median(seg_res(pj, pi, Rcj, tt))
            Rs, ts = rel(Rr, Cr, i, j); e_sen = np.median(seg_res(pj, pi, Rs, ts))
            # common offset
            best_c = (e_true, 0.0)
            for tau in np.arange(-1.0, 1.01, 0.1):
                Ri, Ci = pose_at(Rt, Ct, i, tau); Rj, Cj = pose_at(Rt, Ct, j, tau)
                e = np.median(seg_res(pj, pi, Ri.T @ Rj, Ri.T @ (Cj - Ci)))
                if e < best_c[0]: best_c = (e, tau)
            best_f = (e_true, 0.0, 0.0)
            for ti in np.arange(-1.0, 1.01, 0.2):
                Ri, Ci = pose_at(Rt, Ct, i, ti)
                for tj in np.arange(-1.0, 1.01, 0.2):
                    Rj, Cj = pose_at(Rt, Ct, j, tj)
                    e = np.median(seg_res(pj, pi, Ri.T @ Rj, Ri.T @ (Cj - Ci)))
                    if e < best_f[0]: best_f = (e, ti, tj)
            f_rot = lambda w: np.median(seg_res(pj, pi, cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0] @ Rcj, tt))
            ox, of = cdesc(f_rot)
            dr = np.degrees(np.linalg.norm(ox))
            f_foc = lambda s: np.median(seg_res(pj, pi, Rcj, tt, np.array([[K[0, 0] * s, 0, K[0, 2]], [0, K[1, 1] * s, K[1, 2]], [0, 0, 1]])))
            sc = np.arange(0.9, 1.101, 0.01); ef = [f_foc(s) for s in sc]; kf = int(np.argmin(ef))
            rows.append([i, L, ang, tn, rate[i], float(ex[i] and ex[j]), len(pj), e_true, e_sen, best_c[0], best_c[1], best_f[0], best_f[1],
                         best_f[2], of, dr, ef[kf], sc[kf]] + [A.tags('new').index(tag)])
    print(tag, len(rows), flush=True)
X = np.array(rows)
F = 'i L ang tn rate exact n e_true e_sen e_tauc tauc e_tauf taui tauj e_rot drot e_foc foc tag'.split()
np.savez(f'{N}/t43b/res/res43b.npz', X=X, F=np.array(F))
out = []
def line(name, s):
    if s.sum() < 5: return
    q = X[s]; g = lambda k: np.median(q[:, F.index(k)])
    out.append(f'{name:28s} n {s.sum():4d} | ang {g("ang"):.2f} deg tn {1000 * g("tn"):.1f} mm | med px: true {g("e_true"):.2f} sensor {g("e_sen"):.2f} '
               f'best-common-tau {g("e_tauc"):.2f} best-frame-tau {g("e_tauf"):.2f} free-rot {g("e_rot"):.2f} (|drot| {g("drot"):.3f} deg) focal {g("e_foc"):.2f} (s {g("foc"):.2f}) '
               f'| p90 true {np.percentile(q[:, F.index("e_true")], 90):.2f}')
ang = X[:, 2]; exa = X[:, 5] > 0; slow = X[:, 4] < 30
for nm, s in (('all', np.ones(len(X), bool)), ('slow<30', slow), ('slow both exact', slow & exa), ('slow not both exact', slow & ~exa)):
    line(nm, s)
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 30)):
    s = (ang >= lo) & (ang < hi); line(f'ang {lo}-{hi} exact', s & exa); line(f'ang {lo}-{hi} not exact', s & ~exa)
for L in LAGS: line(f'L={L}', X[:, 1] == L)
out.append(f'common tau hist (frames): {np.histogram(X[:, 10], bins=np.arange(-1.05, 1.1, 0.2))[0].tolist()}')
out.append(f'per-frame tau_i - tau_j hist: {np.histogram(X[:, 12] - X[:, 13], bins=np.arange(-2.1, 2.2, 0.4))[0].tolist()}')
open(f'{N}/t43b/res/res43b.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
