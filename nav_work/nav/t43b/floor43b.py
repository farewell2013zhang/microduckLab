"""t43b/floor43b.py: T43b task 1b - is the camera TRANSLATION of the true pose right? Floor-plane homography (true pose, floor z=0)
predicts every floor feature exactly, including parallax; near floor points (< 0.6 m) are very sensitive to unmodelled camera
translation. Features (Shi-Tomasi + LK, fb <= 0.3 px) are binned by the floor depth of their ray in frame j; per bin the median residual
(objects standing on the floor inflate the far bins, so the near bins decide). Slow pairs (truth rate < 30 deg/s), NEW 12, lags 5 / 10.
Also the rotation-only prediction for comparison. Out res/floor43b.txt."""
import sys, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); import ana43 as A
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]]); Ki = np.linalg.inv(K)
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 60
B = (0, 0.4, 0.6, 1.0, 2.0, 99); rows = []
for tag in A.tags('new'):
    r = np.load(f'{N}/t19/res/rs_{tag}.npz'); Rt, Ct = r['Rt_cv'], r['Ct']
    T = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); st = T['sim_t']; n = len(Rt); rate = A.rate(tag, n)
    for i in range(20, n, STEP):
        if rate[i] >= 30: continue
        gi = cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg', cv2.IMREAD_GRAYSCALE)
        bx = None if np.isnan(T['x0'][i]) else (T['x0'][i], T['y0'][i], T['x1'][i], T['y1'][i])
        for L in (5, 10):
            j = i - L
            if abs((st[i] - st[j]) - 0.06 * L) > 0.02: continue
            gj = cv2.imread(f'{N}/t9/runs/{tag}_frames/{j:06d}.jpg', cv2.IMREAD_GRAYSCALE)
            p0 = cv2.goodFeaturesToTrack(gj, 400, 0.005, 6)
            if p0 is None: continue
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(gj, gi, p0, None, winSize=(21, 21), maxLevel=3)
            pb, s2, _ = cv2.calcOpticalFlowPyrLK(gi, gj, p1, None, winSize=(21, 21), maxLevel=3)
            ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 0.3)
            pj, pi = p0[ok, 0].astype(float), p1[ok, 0].astype(float)
            if bx is not None:
                m = (pi[:, 0] > bx[0] - 15) & (pi[:, 0] < bx[2] + 15) & (pi[:, 1] > bx[1] - 15) & (pi[:, 1] < bx[3] + 15); pj, pi = pj[~m], pi[~m]
            Rcj = Rt[i].T @ Rt[j]; t = Rt[i].T @ (Ct[j] - Ct[i]); nj = Rt[j].T @ np.array([0, 0, 1.0]); cz = Ct[j][2]
            ray = np.c_[pj, np.ones(len(pj))] @ Ki.T; den = ray @ nj; z = np.where(den < -1e-3, -cz / np.minimum(den, -1e-3), 99.0)  # depth (ray scale)
            Hf = K @ (Rcj - np.outer(t, nj) / cz) @ Ki; Hr = K @ Rcj @ Ki
            pr = lambda H: (lambda h: h[:, :2] / h[:, 2:3])(np.c_[pj, np.ones(len(pj))] @ H.T)
            ef = np.linalg.norm(pi - pr(Hf), axis=1); er = np.linalg.norm(pi - pr(Hr), axis=1)
            dist = z * np.linalg.norm(ray, axis=1)
            for b in range(len(B) - 1):
                s = (dist >= B[b]) & (dist < B[b + 1])
                if s.sum() >= 3: rows.append([b, L, np.median(ef[s]), np.median(er[s]), 1000 * np.linalg.norm(t), s.sum(), i, A.tags('new').index(tag)])
    print(tag, len(rows), flush=True)
X = np.array(rows); out = ['floor-depth bin | lag | n pairs | med over pairs of median residual px (full res): floor-homography / rotation-only | p90 floor | med cam move mm']
for b in range(len(B) - 1):
    for L in (5, 10):
        s = (X[:, 0] == b) & (X[:, 1] == L)
        if s.sum(): out.append(f'{B[b]:.1f}-{B[b + 1]:.1f} m | {L} | {s.sum()} | {np.median(X[s, 2]):.2f} / {np.median(X[s, 3]):.2f} | {np.percentile(X[s, 2], 90):.2f} | {np.median(X[s, 4]):.1f}')
np.save(f'{N}/t43b/res/floor43b.npy', X); open(f'{N}/t43b/res/floor43b.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
