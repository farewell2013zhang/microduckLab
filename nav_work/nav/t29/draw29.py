"""t29/draw29.py SUF: 5 longest wrong-born locks (any route, by W) and 3 typical right ones (ON nearest the median of right locks with
ON >= 5) from res/ana29_SUF.json, at the trust-earning frame (first trust-window frame with trust, else birth).
Panels: original | result (green = v19 truth target, magenta = raw net mask of the latest net frame, red = lock point/box,
ToF cells of the newest row: green dot floor, red dot hit (white ring = still vs earlier ToF frames, yellow ring = moved / free before),
blue dot no-floor; cyan box = ToF footprint). Text: route, W/ON, e, q99, turn, ToF counts. Out t29/draw/step1/ (x0.75)."""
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


suf = sys.argv[1]; dd = f'{N}/t29/draw/step1'; os.makedirs(dd, exist_ok=True)
L = json.load(open(f'{N}/t29/res/ana29_{suf}.json'))
W = sorted([o for o in L if not o['right']], key=lambda o: -o['W'])[:5]
R = [o for o in L if o['right'] and o['ON'] >= 5 and o['kind'] in ('net', 'chain', 'mem')]; med = np.median([o['ON'] for o in R])
R = sorted(R, key=lambda o: abs(o['ON'] - med))[:3]
for key, LL in (('wrong', W), ('right', R)):
    for o in LL:
        tag = o['tag']; w = next((x for x in o['win'] if x[5]), o['win'][0] if o['win'] else None); i = w[0] if w else o['i']
        Dl = load(tag, T.RUNS); Rr, F = Dl['R'], Dl['F']; sy = json.load(open(f'{T.RUNS}/{tag}.sync.json'))
        S = robotd_at(Rr, F['stamp_mono'][i:i + 1] + sy['head_lag_ms'] * 1e6)
        hd = {'now_quat': S['tq'][0], 'now_grav': S['grav'][0], 'now_h': float(S['th'][0]), 'tof_pos': S['tpos'][0]}
        C, Rwc = cam_pose(hd, S['odom'][0][0], S['odom'][0][1], S['odom'][0][2], now=True); Rc = Rwc @ P
        rows = [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_{suf}.jsonl')]
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}
        bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]; nm = netmask(tag, i)
        if nm is not None: res[nm] = (0.5 * res[nm] + [127, 0, 127]).astype(np.uint8)
        res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
        k = rows[i]
        if k.get('bb') and k['st'] == 'track': cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (0, 0, 255), 2)
        if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, (0, 0, 255), -1)
        Tf = T.rec(tag); kk = T.row_at(Tf, float(F['sim_t'][i]))
        u0, v0, u1, v1 = T.footprint_px(Rc, K); cv2.rectangle(res, (int(u0), int(v0)), (int(u1), int(v1)), (255, 255, 0), 1)
        if kk >= 0:
            u, v, z, ok = T.cells_px(Tf, kk, Rc, C, K)
            for j in np.where(ok)[0]:
                c = int(Tf['cls'][kk, j]); col = {1: (0, 200, 0), 2: (0, 0, 255), 3: (255, 0, 0)}[c]; pt = (int(u[j]), int(v[j]))
                cv2.circle(res, pt, 4, col, -1)
                if c == 2:
                    a, b = T.still_score(Tf, kk, j)
                    if b > 0: cv2.circle(res, pt, 7, (0, 255, 255), 2)
                    elif a > 0: cv2.circle(res, pt, 7, (255, 255, 255), 1)
        e = w[1] if w else None; q = w[2] if w else None; rt = w[3] if w else None; tf = w[4] if w else {}
        t1 = f"{key} {o['kind']} {tag} f{i} W{o['W']} ON{o['ON']} len{o['len']} d{o['dist']:.1f}m"
        t2 = f"e {e} q99 {q} turn {rt} deg ToF nc{tf.get('nc')} fl{tf.get('nf')} hit{tf.get('nh')} still{tf.get('ns')} mov{tf.get('nm')} dmin{tf.get('dmin') and round(tf['dmin'], 2)}"
        im = np.hstack([bgr, res]); cv2.putText(im, t1, (4, 18), 0, 0.45, (255, 255, 255), 1); cv2.putText(im, t2, (4, 36), 0, 0.42, (255, 255, 255), 1)
        im = cv2.resize(im, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
        p = f"{dd}/{key}_{o['kind']}_{'W' + str(o['W']) if key == 'wrong' else 'ON' + str(o['ON'])}_{tag}_f{i}.jpg"
        cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p, t2)
