"""t28/draw28.py SUF: 5 longest wrong chain-force births (by W) and 3 typical right ones (ON nearest the median of right births with ON >= 5)
from res/ch28_SUF.json. Panels: original | result at birth | result mid-segment (green = v19 truth target, magenta = raw net mask of the latest
net frame, red = lock point/box, yellow = the chain's hits (centroids, oldest small)). Out t28/draw/step1/{wrong,right}_..._fI_nN.jpg (x0.5)."""
import sys, os, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
from load import load
from truth19 import truth_v19
suf = sys.argv[1]; sub = sys.argv[2] if len(sys.argv) > 2 else 'step1'
CD = f'{N}/t19/cache_real'; RD = f'{N}/t9/runs'; dd = f'{N}/t28/draw/{sub}'; os.makedirs(dd, exist_ok=True)
O = json.load(open(f'{N}/t28/res/ch28_{suf}.json'))
W = sorted([o for o in O if not o['right']], key=lambda o: -o['W'])[:5]
R = [o for o in O if o['right'] and o['ON'] >= 5]; med = np.median([o['ON'] for o in R]) if R else 0
R = sorted(R, key=lambda o: abs(o['ON'] - med))[:3]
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


def panel(bgr, tag, i, rows, Z, hits=None, txt=''):
    res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]; nm = netmask(tag, i)
    if nm is not None: res[nm] = (0.5 * res[nm] + [127, 0, 127]).astype(np.uint8)
    res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
    k = rows[i]; hold = 'hold' in (k.get('tr') or []); col = (255, 0, 0) if hold else (0, 0, 255)
    if k.get('bb') and not hold and k['st'] == 'track': cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), col, 2)
    if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, col, -1)
    if hits:
        for n_, (u, v) in enumerate(hits): cv2.circle(res, (int(u), int(v)), 2 + n_ // 2, (0, 255, 255), 1)
    cv2.putText(res, txt + f" f{i} {k['st']} tr{k.get('tr')} d{Z['dist'][i]:.1f}m v{Z['speed'][i]:.2f}", (4, 20), 0, 0.42, (255, 255, 255), 1)
    return res


for key, L in (('wrong', W), ('right', R)):
    for o in L:
        tag, i = o['tag'], o['i']; n = o['len']
        rows = [json.loads(l) for l in open(f'{N}/t28/out/{tag}.trk_rp_{suf}.jsonl')]
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, RD)['F']
        ch = None
        for l in open(f'{N}/t28/out/{tag}.ch_rp_{suf}.jsonl'):
            c = json.loads(l)
            if c['i'] == i: ch = c
        hits = [(x['cu'], x['cv']) for x in ch['h']] if ch else None
        b0 = cv2.imread(F['path'][i]); im = i + n // 2; b1 = cv2.imread(F['path'][im])
        f = o['f']
        t = f"{key} {tag} W{o['W']} ON{o['ON']} t1={o['t1']} ns{f.get('ns')} e{f.get('e_mean', 0):.1f} lt{f.get('light', 0):.2f} wtrv{f.get('wtrv', -1):.2f}"
        im_ = np.hstack([b0, panel(b0, tag, i, rows, Z, hits, 'birth'), panel(b1, tag, im, rows, Z, None, 'mid')])
        cv2.putText(im_, t, (4, 350), 0, 0.5, (255, 255, 255), 1)
        im_ = cv2.resize(im_, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        p = f"{dd}/{key}_{'W' + str(o['W']) if key == 'wrong' else 'ON' + str(o['ON'])}_{tag}_f{i}_n{n}.jpg"
        cv2.imwrite(p, im_, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
