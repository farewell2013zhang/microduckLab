"""t7n/align_check.py: how well does the sensors' camera step carry the frame before onto this one?
Per frame pair: LK points on the background (outside the mover's bbox + 40 px / outside the mover label), tracked from the
frame before to this frame; their positions predicted by the step's floor homography (as motion_net.carried); the residual
= median |predicted - tracked| in full-size px (360x640), only points with good LK status. Twin: s8/s9 plain, truth pose and
robotd pose; training: datagen scenes (rel/step as stored = sensor model). Prints p50/p90 of the per-pair medians."""
import sys, json, glob, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')


def resid(a, b, H, keep):
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    p = cv2.goodFeaturesToTrack(gb, 300, 0.01, 8, mask=keep.astype(np.uint8))
    if p is None or len(p) < 10: return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(gb, ga, p, None, winSize=(21, 21), maxLevel=4)
    q2, st2, _ = cv2.calcOpticalFlowPyrLK(ga, gb, q, None, winSize=(21, 21), maxLevel=4)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(q2 - p, axis=-1)[:, 0] < 1.0)
    if ok.sum() < 10: return None
    pr = cv2.perspectiveTransform(p[ok], H)
    return float(np.median(np.linalg.norm(pr - q[ok], axis=-1))), float(np.median(np.linalg.norm(q[ok] - p[ok], axis=-1)))


def Hof(K, rel, stp, nrm, hgt):
    return K @ (rel + np.outer(stp, nrm) / max(hgt, 1e-6)) @ np.linalg.inv(K)


def twin(tag, which):
    import twin_eval as E
    from load import robotd_at
    F, Z, pose, mv, still = E.setup(tag)
    K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]])
    out = []
    for i in list(mv[:100]):
        R1, C1 = pose(i); R0, C0 = pose(i - 1)
        a = cv2.cvtColor(cv2.imread(F['path'][i]), cv2.COLOR_BGR2RGB); b = cv2.cvtColor(cv2.imread(F['path'][i - 1]), cv2.COLOR_BGR2RGB)
        keep = np.ones(a.shape[:2], bool)
        keep[max(0, int(Z['y0'][i - 1]) - 40):max(0, int(Z['y1'][i - 1]) + 41), max(0, int(Z['x0'][i - 1]) - 40):max(0, int(Z['x1'][i - 1]) + 41)] = False
        r = resid(a, b, Hof(K, R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2])), keep)
        if r: out.append(r)
    return np.array(out)


def train(paths):
    out = []
    for p in paths:
        z = np.load(p); rgb, lab = z['rgb'], z['label']; K = z['K_half'].copy()
        for f in range(1, len(rgb), 6):
            a = cv2.resize(rgb[f], (360, 640)); b = cv2.resize(rgb[f - 1], (360, 640)); Kf = K.copy(); Kf[:2] *= 2
            keep = cv2.resize(((lab[f - 1] & 7) != 1).astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
            keep = cv2.erode(keep.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
            r = resid(a, b, Hof(Kf, z['rel'][f], z['step'][f], z['normal'][f - 1], z['height'][f - 1]), keep)
            if r: out.append(r)
    return np.array(out)


if __name__ == '__main__':
    res = {}
    for tag in ('t7r_l_s8', 't7r_l_s9'):
        r = twin(tag, 'truth'); res[tag] = r
    ps = sorted(glob.glob('/Users/samsung-pc/MicroduckLab/vision-sim/data/datagen/s1*.npz'))[:8] + sorted(glob.glob('/Users/samsung-pc/MicroduckLab/vision-sim/data/datagen/s2*.npz'))[:4]
    res['train'] = train(ps)
    for k, r in res.items():
        print(k, 'n', len(r), 'residual px p50/p90 %.2f / %.2f' % tuple(np.percentile(r[:, 0], [50, 90])), ' raw image motion p50/p90 %.1f / %.1f' % tuple(np.percentile(r[:, 1], [50, 90])))
