"""t31b/draw31b.py ARM CACHEDIR [n=4]: error images of ARM vs c3m3 (c3c rows t29) on the 12 tuning recs.
(a) new wrong locks: runs of frames where ARM tracks off target and c3m3 does not (c3m3 on target or not tracking); longest n runs.
(b) lost kept: runs where the target is visible and not still >= 3 s, c3m3 is on target and ARM is not; longest n runs.
Drawn at the run's first frame (top) and middle frame (below). Panels: original | result (green = v19 truth target, magenta = ARM net mask
from CACHEDIR (fused for fb arms, before the epi gate), red = ARM lock box/point, blue ring = c3m3 lock point). Out t31b/draw/ (x0.75)."""
import sys, os, json, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7', 't19/truth'): sys.path.insert(0, f'{N}/{p}')
from load import load
from truth19 import truth_v19
RUNS = f'{N}/t9/runs'
arm, CD = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
dd = f'{N}/t31b/draw'; os.makedirs(dd, exist_ok=True)
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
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


def runs_of(L):
    out = []; i = 0; m = len(L)
    while i < m:
        if L[i]:
            j = i
            while j + 1 < m and L[j + 1]: j += 1
            out.append((j - i + 1, i, j)); i = j + 1
        else: i += 1
    return out


R = {'newwrong': [], 'lostkept': []}
for tag in TAGS:
    zb = np.load(f'{N}/t29/sc/frames_{tag}_rp_c3c_v19.npz'); za = np.load(f'{N}/t31b/sc/frames_{tag}_rp_{arm}_v19.npz')
    m = min(len(zb['vis']), len(za['vis'])); vis = zb['vis'][:m]
    sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:m]; ss = np.zeros(m); c = 0
    for i in range(m): c = c + 1 if sp[i] <= 0.1 else 0; ss[i] = c / 15
    wa = za['trk'][:m] & ~za['on'][:m]; wb = zb['trk'][:m] & ~zb['on'][:m]
    R['newwrong'] += [(ln, tag, i0, i1) for ln, i0, i1 in runs_of(wa & ~wb)]
    R['lostkept'] += [(ln, tag, i0, i1) for ln, i0, i1 in runs_of(vis & (ss < 3) & zb['on'][:m] & ~za['on'][:m])]
for k in R:
    R[k].sort(reverse=True); print(f'{k}: total frames {sum(r[0] for r in R[k])} runs {len(R[k])}')
for k in R:
    for ln, tag, i0, i1 in R[k][:n]:
        ra = [json.loads(l) for l in open(f'{N}/t31b/out/{tag}.trk_rp_{arm}.jsonl')]; rb = [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')]
        F = load(tag, RUNS)['F']; Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {q: Z[q] for q in Z.files}
        ims = []
        for i in (i0, (i0 + i1) // 2):
            bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]; nmk = netmask(tag, i)
            if nmk is not None: res[nmk] = (0.5 * res[nmk] + [127, 0, 127]).astype(np.uint8)
            res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
            a, b = ra[i], rb[i]
            if a.get('bb') and a['st'] == 'track': cv2.rectangle(res, tuple(a['bb'][:2]), tuple(a['bb'][2:]), (0, 0, 255), 2)
            if a.get('u') is not None and a['st'] == 'track': cv2.circle(res, (int(a['u']), int(a['v'])), 6, (0, 0, 255), -1)
            if b.get('u') is not None and b['st'] == 'track': cv2.circle(res, (int(b['u']), int(b['v'])), 9, (255, 0, 0), 2)
            t1 = f"{arm} {k} {tag} f{i} (run f{i0}-{i1}, {ln} fr)"
            t2 = f"{arm}: {a['st']} {a.get('path')} tr {a.get('tr')} | c3m3: {b['st']} {b.get('path')} tr {b.get('tr')}"
            im = np.hstack([bgr, res]); cv2.putText(im, t1, (4, 18), 0, 0.45, (255, 255, 255), 1); cv2.putText(im, t2[:110], (4, 36), 0, 0.40, (255, 255, 255), 1)
            ims.append(im)
        im = cv2.resize(np.vstack(ims), None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
        p = f'{dd}/{arm}_{k}_{ln}fr_{tag}_f{i0}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p, '|', t2)
