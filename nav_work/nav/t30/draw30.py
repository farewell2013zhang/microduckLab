"""t30/draw30.py ARM [n=3]: the n biggest kept3 losses of ARM vs c3m3 (c3c) on the 12 tuning recs: runs of consecutive frames where the
target is visible and not still >= 3 s, c3m3 is on target and ARM is not. Drawn at the run's first frame (+ the frame 1/2 in, below).
Panels: original | result (green = v19 truth target, magenta = raw net mask, red = ARM lock box/point, blue ring = c3m3 lock point,
ToF cells: green floor / red hit / blue no-floor, white ring still; cyan box = ToF footprint). Text: what ARM did (st, path, trust info).
Out t30/draw/ (x0.75)."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7', 't7q', 'g7', 't19/truth', 't28', 't29'): sys.path.insert(0, f'{N}/{p}')
from load import load, robotd_at
from cam import cam_pose
from common import K, P
from truth19 import truth_v19
import tof29 as T
import glob
CD = f'{N}/t19/cache_real'
_nc = {}


def netmask(tag, i):
    if tag not in _nc:
        _nc[tag] = []
        for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
            z = np.load(f); _nc[tag].append((f, [int(z[f'i_{j}']) for j in range(int(z['n']))]))
    best = None
    for f, ii in _nc[tag]:
        for j, x in enumerate(ii):
            if x <= i and (best is None or x > best[0]): best = (x, f, j)
    if best is None: return None
    z = np.load(best[1]); j = best[2]; sh = tuple(z[f'shape_{j}'])
    return np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)



def od(a):
    return f'{N}/t30' if os.path.exists(f'{N}/t30/sc/frames_t9b_l_s37_rp_{a}_v19.npz') else f'{N}/t29'


arm = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3; dd = f'{N}/t30/draw'; os.makedirs(dd, exist_ok=True)
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
runs = []
for tag in TAGS:
    zb = np.load(f'{od("c3c")}/sc/frames_{tag}_rp_c3c_v19.npz'); za = np.load(f'{od(arm)}/sc/frames_{tag}_rp_{arm}_v19.npz')
    m = min(len(zb['vis']), len(za['vis'])); vis = zb['vis'][:m]
    sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:m]; ss = np.zeros(m); c = 0
    for i in range(m): c = c + 1 if sp[i] <= 0.1 else 0; ss[i] = c / 15
    L = vis & (ss < 3) & zb['on'][:m] & ~za['on'][:m]
    i = 0
    while i < m:
        if L[i]:
            j = i
            while j + 1 < m and L[j + 1]: j += 1
            runs.append((j - i + 1, tag, i, j)); i = j + 1
        else: i += 1
runs.sort(reverse=True)
print('total loss frames', sum(r[0] for r in runs), 'runs', len(runs))
for ln, tag, i0, i1 in runs[:n]:
    ra = [json.loads(l) for l in open(f'{od(arm)}/out/{tag}.trk_rp_{arm}.jsonl')]; rb = [json.loads(l) for l in open(f'{od("c3c")}/out/{tag}.trk_rp_c3c.jsonl')]
    Dl = load(tag, T.RUNS); F = Dl['F']; Rr = Dl['R']; sy = json.load(open(f'{T.RUNS}/{tag}.sync.json'))
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}; Tf = T.rec(tag)
    ims = []
    for i in (i0, (i0 + i1) // 2):
        S = robotd_at(Rr, F['stamp_mono'][i:i + 1] + sy['head_lag_ms'] * 1e6)
        hd = {'now_quat': S['tq'][0], 'now_grav': S['grav'][0], 'now_h': float(S['th'][0]), 'tof_pos': S['tpos'][0]}
        C, Rwc = cam_pose(hd, S['odom'][0][0], S['odom'][0][1], S['odom'][0][2], now=True); Rc = Rwc @ P
        bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]; nmk = netmask(tag, i)
        if nmk is not None: res[nmk] = (0.5 * res[nmk] + [127, 0, 127]).astype(np.uint8)
        res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
        u0, v0, u1, v1 = T.footprint_px(Rc, K); cv2.rectangle(res, (int(u0), int(v0)), (int(u1), int(v1)), (255, 255, 0), 1)
        kk = T.row_at(Tf, float(F['sim_t'][i]))
        if kk >= 0:
            u, v, z, ok = T.cells_px(Tf, kk, Rc, C, K)
            for j in np.where(ok)[0]:
                c = int(Tf['cls'][kk, j]); pt = (int(u[j]), int(v[j])); cv2.circle(res, pt, 4, {1: (0, 200, 0), 2: (0, 0, 255), 3: (255, 0, 0)}[c], -1)
                if c == 2 and T.still_score(Tf, kk, j)[0] > 0: cv2.circle(res, pt, 7, (255, 255, 255), 1)
        a, b = ra[i], rb[i]
        if a.get('bb') and a['st'] == 'track': cv2.rectangle(res, tuple(a['bb'][:2]), tuple(a['bb'][2:]), (0, 0, 255), 2)
        if a.get('u') is not None and a['st'] == 'track': cv2.circle(res, (int(a['u']), int(a['v'])), 6, (0, 0, 255), -1)
        if b.get('u') is not None and b['st'] == 'track': cv2.circle(res, (int(b['u']), int(b['v'])), 9, (255, 0, 0), 2)
        t1 = f"{arm} kept3 loss {tag} f{i} (run f{i0}-{i1}, {ln} fr)"
        t2 = f"{arm}: {a['st']} {a.get('path')} tr {a.get('tr')} dr {a.get('dr')} | c3m3: {b['st']} {b.get('path')} tr {b.get('tr')}"
        im = np.hstack([bgr, res]); cv2.putText(im, t1, (4, 18), 0, 0.45, (255, 255, 255), 1); cv2.putText(im, t2[:110], (4, 36), 0, 0.40, (255, 255, 255), 1)
        ims.append(im)
    im = cv2.resize(np.vstack(ims), None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    p = f'{dd}/{arm}_kept3loss_{ln}fr_{tag}_f{i0}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p, t2)
