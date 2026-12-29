"""ess.py SEED i...: diagnostic - relative rotation between frame i and its con2 partner j from image tracks
(KLT + essential matrix, RANSAC) vs the pose prior (POSE odom/truth). Prints the residual rotation in camera-j axes."""
import sys, os, math, numpy as np, cv2
ARGV = sys.argv[:]
sys.argv = [ARGV[0], ARGV[1]]
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
exec(src)
K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1.0]])
# camera axes (x fwd, y left, z up) -> OpenCV (x right, y down, z fwd)
M = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.0]])
for i in map(int, ARGV[2:]):
    n, w = fr[i]; Ci, Ri = pose(w - LAT)
    for jj in range(i - 1, max(-1, i - 14), -1):
        Cj, Rj = pose(fr[jj][1] - LAT)
        if np.hypot(*(Ci[:2] - Cj[:2])) >= MINB:
            break
    sm = lambda im: cv2.GaussianBlur(cv2.medianBlur(im, 5), (5, 5), 0)
    gi = cv2.cvtColor(sm(cv2.imread(f'{CAM}/{n:05d}.jpg')), cv2.COLOR_BGR2GRAY)
    gj = cv2.cvtColor(sm(cv2.imread(f'{CAM}/{fr[jj][0]:05d}.jpg')), cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(gj, 400, 0.01, 10, blockSize=9)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gj, gi, p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(gi, gj, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 1.5)
    a, b = np.ascontiguousarray(p0[ok, 0], np.float64), np.ascontiguousarray(p1[ok, 0], np.float64)
    if ok.sum() < 8:
        print(f'f{n}: only {ok.sum()} tracks'); continue
    E, inl = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    _, Rcv, tcv, inl2 = cv2.recoverPose(np.ascontiguousarray(E[:3]), a, b, K, mask=inl.copy())
    # Rcv maps j-camera (cv) points to i-camera (cv): X_i = Rcv X_j + t.  World: X_w = Rw* M^T X_cv + C
    # => R_ij(world-cam) : Ri_img = Rj_img @ ...; image says Ri = Rj @ M.T @ Rcv.T @ M
    Ri_img = Rj @ M.T @ Rcv.T @ M
    dR = Ri.T @ Ri_img  # residual in camera-i axes (identity if prior matches)
    rv = cv2.Rodrigues(dR)[0][:, 0]
    tw = Rj @ M.T @ (-Rcv.T @ tcv[:, 0])  # direction of i's centre from j in world
    tp = (Ci - Cj); tp /= np.linalg.norm(tp)
    print(f'f{n} vs f{fr[jj][0]}: tracks {ok.sum()} inliers {int(inl2.sum() / 255 if inl2.max() > 1 else inl2.sum())}; residual rot (deg, cam x/y/z = roll/pitch/yaw) '
          f'{np.degrees(rv).round(2).tolist()}; translation dir angle img vs prior {math.degrees(math.acos(np.clip(tw @ tp, -1, 1))):.1f} deg')
