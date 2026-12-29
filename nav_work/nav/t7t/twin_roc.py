"""t7t/twin_roc.py NET [NET ...]: operating-point-free comparison on the twin (same fixed moving-frame sample as twin_eval7t, base).
Per net and recording: the equal-prior p(moving) at the net's size (Runner q_lo); truth = box mask (as twin_eval) at net size;
background = outside the box bbox + 40 px. Reports pixel AP and frame-mean recall at the thresholds giving pooled background FP
0.2 / 0.5 / 1 / 2 %. Out: t7t/res_net/roc_NET.json"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import twin_eval7t as E, epi_cue as EC
from motion_net import Runner
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/res_net'
TAGS = ('t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9')
K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]])


def q_frame(net, F, Z, pose, i):
    R1, C1 = pose(i); R0, C0 = pose(i - 1)
    bgr = cv2.imread(F['path'][i]); a = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); b = cv2.cvtColor(cv2.imread(F['path'][i - 1]), cv2.COLOR_BGR2RGB)
    y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
    pm = np.zeros(bgr.shape[:2], bool); pm[max(0, y0 - 20):max(0, y1 + 21), max(0, x0 - 20):max(0, x1 + 21)] = True
    bm = E.box_mask(bgr) & pm
    excl = np.zeros(bgr.shape[:2], bool); excl[max(0, y0 - 40):max(0, y1 + 41), max(0, x0 - 40):max(0, x1 + 41)] = True
    if E.TRUTH_V:   # T7v truth (as twin_eval7t)
        bm, amb = E.truth_v(bgr, Z, i)
        if amb or bm.sum() < 40: return None
        uvs = Z['uv'][i] + [Z['sx'][i], Z['sy'][i]]; (x0, y0), (x1, y1) = np.floor(uvs.min(0)).astype(int), np.ceil(uvs.max(0)).astype(int)
        excl = np.zeros(bgr.shape[:2], bool); excl[max(0, y0 - 40):max(0, y1 + 41), max(0, x0 - 40):max(0, x1 + 41)] = True
    rel, stp, nrm, hgt = R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2])
    js = [i]
    while len(js) <= EC.LONG_CAP and js[-1] > 0 and F['sim_t'][js[-1]] - F['sim_t'][js[-1] - 1] < 0.1: js.append(js[-1] - 1)
    js = js[::-1]; past = mid = None
    frs = [b if j == i - 1 else (a if j == i else cv2.cvtColor(cv2.imread(F['path'][j]), cv2.COLOR_BGR2RGB)) for j in js]
    P_ = [pose(j) for j in js]
    stp_ = [None] + [(P_[q][0].T @ P_[q - 1][0], P_[q][0].T @ (P_[q - 1][1] - P_[q][1])) for q in range(1, len(js))]
    flo = [(Pq[0].T @ np.array([0, 0, -1.0]), float(Pq[1][2])) for Pq in P_]
    if len(js) >= 3:
        _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(frs, stp_, flo)
    o = net(a, b, rel, stp, nrm, hgt, K, past, mid)
    q = o['q_lo']; h, w = q.shape
    tb = cv2.resize(bm.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
    bg = cv2.resize((~excl).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return q, tb, bg


for name in sys.argv[1:]:
    net = Runner(name); res = {}
    for tag in TAGS:
        F, Z, pose, mv, still = E.setup(tag)
        hp, hn = np.zeros(1000), np.zeros(1000); per = []
        for i in mv:
            r_ = q_frame(net, F, Z, pose, i)
            if r_ is None: continue
            q, tb, bg = r_
            if not tb.any(): continue
            hp += np.histogram(q[tb], 1000, (0, 1))[0]; hn += np.histogram(q[bg], 1000, (0, 1))[0]
            per.append(np.histogram(q[tb], 1000, (0, 1))[0] / tb.sum())
        per = np.array(per)
        fp_at = np.cumsum(hn[::-1])[::-1] / hn.sum()   # FP if threshold = bin k
        rec_at = np.cumsum(per[:, ::-1], 1)[:, ::-1].mean(0)
        tp = np.cumsum(hp[::-1]); fpc = np.cumsum(hn[::-1]); prec = tp / np.maximum(tp + fpc, 1); rc = tp / hp.sum()
        ap = float(np.sum(np.diff(np.r_[0, rc]) * prec))
        r = dict(n=len(per), ap=round(ap, 4))
        for fp in (0.002, 0.005, 0.01, 0.02):
            k = int(np.argmax(fp_at <= fp)); r[f'rec@fp{100*fp:g}%'] = round(float(rec_at[k]), 4)
        res[tag] = r; print(name, tag, r, flush=True)
    json.dump(res, open(f'{OUT}/roc_{name}' + ('_v' if E.TRUTH_V else '') + '.json', 'w'), indent=1)
