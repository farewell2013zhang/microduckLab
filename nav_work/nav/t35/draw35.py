"""t35/draw35.py SUF KIND [N] [TAGS]: images of an arm (original | result; green = v19 truth, red = lock point / box, blue ring = EH hold point,
yellow ring = c3m3 lock point at that frame). KIND: ehwrong = longest runs of EH frames with the target visible but not ON or not visible;
lost = longest runs of still<3s visible lost frames of class A/B (stop35 classes) in the arm; gain = runs ON in the arm but lost in c3m3.
Each image: run start | middle | end (x0.5). Out t35/draw/SUF_KIND_*.jpg"""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7', 'g7', 't19/truth'): sys.path.insert(0, f'{N}/{p}')
from load import load
from truth19 import truth_v19
suf, kind = sys.argv[1], sys.argv[2]; NN = int(sys.argv[3]) if len(sys.argv) > 3 else 4
TAGS = sys.argv[4:] or [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]


def runs(x):
    R = []; i = 0
    while i < len(x):
        if x[i]:
            j = i
            while j < len(x) and x[j]: j += 1
            R.append((i, j)); i = j
        else: i += 1
    return R


C = []
for tag in TAGS:
    fa = np.load(f'{N}/t35/sc/frames_{tag}_rp_{suf}_v19.npz'); fb = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz')
    vis, on, onb = fa['vis'].astype(bool), fa['on'].astype(bool), fb['on'].astype(bool); n = len(vis)
    rows = [json.loads(l) for l in open(f'{N}/t35/out/{tag}.trk_rp_{suf}.jsonl')][:n]
    eh = np.array([isinstance(r.get('tr'), list) and 'eh' in r['tr'] for r in rows])
    sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]; st = sp <= 0.1
    sc = np.zeros(n); c = 0
    for i in range(n): c = c + 1 if st[i] else 0; sc[i] = c
    still3 = st & (sc < 45)
    if kind == 'ehwrong': x = eh & ~(vis & on)
    elif kind == 'lost': x = still3 & vis & ~on
    else: x = still3 & vis & on & ~onb
    for a, b in runs(x): C.append((b - a, tag, a, b))
C.sort(reverse=True); dd = f'{N}/t35/draw'; os.makedirs(dd, exist_ok=True); cache = {}
for L_, tag, a, b in C[:NN]:
    if tag not in cache:
        cache[tag] = (load(tag, f'{N}/t9/runs')['F'], [json.loads(l) for l in open(f'{N}/t35/out/{tag}.trk_rp_{suf}.jsonl')],
                      [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')], {k: v for k, v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()})
    F, rows, rb, Z = cache[tag]; ims = []
    for i in (a, (a + b) // 2, b - 1):
        bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]; res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
        r = rows[i]; e = isinstance(r.get('tr'), list) and 'eh' in r['tr']
        if r['st'] == 'track' and r.get('u') is not None:
            if r.get('bb') and not e: cv2.rectangle(res, tuple(r['bb'][:2]), tuple(r['bb'][2:]), (0, 0, 255), 2)
            cv2.circle(res, (int(r['u']), int(r['v'])), 6, (0, 0, 255), -1)
            if e: cv2.circle(res, (int(r['u']), int(r['v'])), 12, (255, 0, 0), 3)
        q = rb[i]
        if q['st'] == 'track' and q.get('u') is not None: cv2.circle(res, (int(q['u']), int(q['v'])), 9, (0, 255, 255), 2)
        cv2.putText(res, f"f{i} {r['st']}{' EH' if e else ''} dr{r.get('dr')} spd{Z['speed'][i]:.2f}", (4, 18), 0, 0.5, (255, 255, 255), 1)
        ims.append(np.hstack([bgr, res]))
    im = cv2.resize(np.vstack(ims) if ims[0].shape[1] > ims[0].shape[0] else np.hstack(ims), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    p = f'{dd}/{suf}_{kind}_{tag}_f{a}_n{L_}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
