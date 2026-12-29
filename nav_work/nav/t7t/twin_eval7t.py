"""t7f/twin_eval7f.py (from t7n/twin_eval.py; nets with meta epi get past / mid frames from the history, camera steps from the
same true pose; only COND base used). Original: t7n/twin_eval.py NET TAG [COND ...]: design 055 T7n - the motion net NET on twin frames (held-out recordings t7r/t7t s8/s9),
camera step from the simulator's true pose (as t7/netcheck2.py 'truth'), on a FIXED sample of frames (same for every net):
  moving: box visible >= 400 px and moving > 0.1 m/s (up to 200 frames, rng 1);  still: camera turned < 3 deg/s and moved
  < 5 mm over the step, box >= 400 px and >= 0.3 m/s (up to 200).
Per frame: recall = share of the box's pixels (t7/truth.py HSV mask inside the projected bbox + 20 px) called moving;
flagged = recall > 2 %; background FP = share of the pixels outside the box's bbox + 40 px called moving.
COND (ablations, applied to both pictures): base | noise (Gaussian sd 3 at full size, as the sim's camera noise) | swaprb
(R<->B: an orange box becomes blue) | gray | fovcrop (centre crop to the sim camera's field of view, K adjusted) |
gap2 (frame before = i-2) | zero (frame before = this frame: no motion at all; recall should be ~0) | blur (Gaussian 1.2 px).
Out: t7n/res/twin_NET_TAG.json"""
import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import epi_cue as EC
from load import load, robotd_at, RUNS
from cam import qmat, F as FPX, CX, CY, CAM_DL, CAM_DH
from truth import box_mask, truth_v
TRUTH_V = os.environ.get('TRUTH') == 'v'   # T7v: registered-outline truth; cannot-tell / < 40 px frames are skipped (None)
import torch; torch.set_num_threads(2)
from motion_net import Runner

OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/res_net'; os.makedirs(OUT, exist_ok=True)
SIM_FX = 320 / np.tan(np.radians(31.0))  # vision-sim camera (track_sim: 62 deg on the 640 side)


def setup(tag):
    D = load(tag); R, F, T = D['R'], D['F'], D['T']; sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
    Z = np.load(f'{RUNS}/{tag}.truth.npz')
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    st = T['st']; q = T['quat'].copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    def li(a, t): return np.array([np.interp(t, st, a[:, j]) for j in range(a.shape[1])])
    def pose(i):
        t = F['sim_t'][i]; qq = li(q, t); qq /= np.linalg.norm(qq); p = li(T['trunk'], t)
        Rt = qmat(qq); Rwc = Rt @ qmat(S['tq'][i]); C = p + Rt @ S['tpos'][i]
        C = C + Rwc @ np.array([0.0, CAM_DL, 0.0]) + np.array([0.0, 0.0, CAM_DH]); return Rwc @ P, C
    ok = np.r_[False, False, (np.abs(np.diff(F['sim_t']) - 0.06) < 0.01)[1:] & (np.abs(np.diff(F['sim_t']) - 0.06) < 0.01)[:-1]] & (F['sim_t'] > st[0]) & (F['sim_t'] < st[-1])
    rng = np.random.default_rng(1)
    mvi = np.nonzero(ok & (Z['npx'] >= 400) & (Z['speed'] > 0.1))[0]
    mv = np.sort(rng.choice(mvi, min(200, len(mvi)), replace=False))
    still = []
    for i in np.nonzero(ok & (Z['npx'] >= 400) & (Z['speed'] >= 0.3))[0]:
        R1, C1 = pose(i); R0, C0 = pose(i - 1)
        ang = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R0) - 1) / 2, -1, 1))) / 0.06
        if ang < 3 and np.linalg.norm(C1 - C0) < 0.005: still.append(i)
    still = np.array(still, int)
    if len(still) > 200: still = np.sort(rng.choice(still, 200, replace=False))
    return F, Z, pose, mv, still


def apply(cond, a, rng):
    if cond == 'noise': return np.clip(a + rng.normal(0, 3, a.shape), 0, 255).astype(np.uint8)
    if cond == 'swaprb': return a[..., ::-1].copy()
    if cond == 'gray': return np.repeat(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)[..., None], 3, -1)
    if cond == 'blur': return cv2.GaussianBlur(a, (0, 0), 1.2)
    return a


def frame_eval(net, F, Z, pose, i, cond, rng, K):
    j = i - 2 if cond == 'gap2' else i - 1
    R1, C1 = pose(i); R0, C0 = pose(j)
    bgr = cv2.imread(F['path'][i]); a = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(cv2.imread(F['path'][j]), cv2.COLOR_BGR2RGB)
    pm = np.zeros(bgr.shape[:2], bool)
    y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
    pm[max(0, y0 - 20):max(0, y1 + 21), max(0, x0 - 20):max(0, x1 + 21)] = True
    bm = box_mask(bgr) & pm
    excl = np.zeros(bgr.shape[:2], bool); excl[max(0, y0 - 40):max(0, y1 + 41), max(0, x0 - 40):max(0, x1 + 41)] = True
    if TRUTH_V:
        bm, amb = truth_v(bgr, Z, i)
        if amb or bm.sum() < 40: return None
        uvs = Z['uv'][i] + [Z['sx'][i], Z['sy'][i]]; (x0, y0), (x1, y1) = np.floor(uvs.min(0)).astype(int), np.ceil(uvs.max(0)).astype(int)
        excl = np.zeros(bgr.shape[:2], bool); excl[max(0, y0 - 40):max(0, y1 + 41), max(0, x0 - 40):max(0, x1 + 41)] = True
    rel, stp, nrm, hgt = R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2])
    if cond == 'zero':
        b = a.copy(); rel, stp = np.eye(3), np.zeros(3)
    Ku = K
    if cond == 'fovcrop':
        cw, ch = int(round(2 * FPX * 180 / SIM_FX)), int(round(2 * FPX * 320 / SIM_FX))
        xs, ys = (360 - cw) // 2, (640 - ch) // 2
        crop = lambda im: cv2.resize(im[ys:ys + ch, xs:xs + cw], (360, 640), interpolation=cv2.INTER_LINEAR)
        a, b = crop(a), crop(b)
        bm = cv2.resize(bm[ys:ys + ch, xs:xs + cw].astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
        excl = cv2.resize(excl[ys:ys + ch, xs:xs + cw].astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
        s = 360 / cw; Ku = np.array([[FPX * s, 0, 179.5], [0, FPX * s, 319.5], [0, 0, 1.0]])
    a, b = apply(cond, a, rng), apply(cond, b, rng)
    past = mid = None
    if getattr(net, 'epi', False) and cond == 'base':
        js = [i]
        while len(js) <= EC.LONG_CAP and js[-1] > 0 and F['sim_t'][js[-1]] - F['sim_t'][js[-1] - 1] < 0.1: js.append(js[-1] - 1)
        js = js[::-1]
        frs = [b if j == i - 1 else (a if j == i else cv2.cvtColor(cv2.imread(F['path'][j]), cv2.COLOR_BGR2RGB)) for j in js]
        P_ = [pose(j) for j in js]
        stp_ = [None] + [(P_[q][0].T @ P_[q - 1][0], P_[q][0].T @ (P_[q - 1][1] - P_[q][1])) for q in range(1, len(js))]
        flo = [(Pq[0].T @ np.array([0, 0, -1.0]), float(Pq[1][2])) for Pq in P_]
        if len(js) >= 3:
            _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(frs, stp_, flo)
    m = net(a, b, rel, stp, nrm, hgt, Ku, past, mid)['mask'] > 0
    rec = float(m[bm].mean()) if bm.any() else 0.0
    fp = float(m[~excl].mean()) if (~excl).any() else 0.0
    return rec, fp, m, a, bm


def summarise(rows):
    r = np.array([x[0] for x in rows]); f = np.array([x[1] for x in rows])
    return dict(n=len(rows), recall_mean=round(float(r.mean()), 4), recall_p50=round(float(np.median(r)), 4),
                flagged_pct=round(float(100 * np.mean(r > 0.02)), 1), bg_fp_pct=round(float(100 * f.mean()), 3),
                fp_frames_pct=round(float(100 * np.mean(f > 0.005)), 1))


if __name__ == '__main__':
    name, tag = sys.argv[1], sys.argv[2]; conds = sys.argv[3:] or ['base']
    net = Runner(name); K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]])
    F, Z, pose, mv, still = setup(tag)
    pth = f'{OUT}/twin_{name}_{tag}' + ('_v' if TRUTH_V else '') + '.json'
    res = json.load(open(pth)) if os.path.exists(pth) else {}
    for cond in conds:
        for nm, idx in (('moving', mv), ('still', still)):
            rng = np.random.default_rng(7)
            ev = [(i, frame_eval(net, F, Z, pose, i, cond, rng, K)) for i in idx]
            idx = np.array([i for i, e in ev if e is not None], int); rows = [e[:2] for i, e in ev if e is not None]
            res[f'{cond}/{nm}'] = summarise(rows)
            res[f'{cond}/{nm}']['rows'] = [[int(i), round(r, 4), round(f, 5), int(Z['npx'][i])] for i, (r, f) in zip(idx, rows)]; print(name, tag, cond, nm, {k: v for k, v in res[f'{cond}/{nm}'].items() if k != 'rows'}, flush=True)
    json.dump(res, open(pth, 'w'), indent=1)
