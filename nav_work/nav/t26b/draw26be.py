"""t24/draw23e.py = t22/draw22e.py with t23 paths (cls from err23, rows t24/out).
t22/draw22e.py ARM NETNAME CACHEDIR: one drawing per err22 class (wrong-lock: falseblob / slide / hold; lost-kept: stopped / missed / sparse /
notlocked) = the longest run of that class over the 12 recs, middle frame. Panels: original | result (green = v19 truth target, magenta = raw
net mask of the latest net frame, red dot/box = lock, blue = stopped-target hold). Out t22/draw/classes_ARM/CLASS_TAG_fI_nN.jpg (x0.5)."""
import sys, os, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
from load import load
from truth19 import truth_v19
arm, nn, CD = sys.argv[1:4]; RD = f'{N}/t9/runs'; dd = f'{N}/t26b/draw/classes_{arm}'; os.makedirs(dd, exist_ok=True)
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
best = {}
for tag in TAGS:
    C = np.load(f'{N}/t26b/res/cls_{arm}_{tag}.npz')
    for key in ('W', 'L'):
        c = C[key]; i = 0
        while i < len(c):
            if c[i]:
                j = i
                while j < len(c) and c[j] == c[i]: j += 1
                k = (key, c[i])
                if j - i > best.get(k, (0,))[0]: best[k] = (j - i, tag, (i + j) // 2)
                i = j
            else: i += 1
def netmask(tag, i):
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); ii = [int(z[f'i_{j}']) for j in range(int(z['n']))]
        if ii[0] <= i <= ii[-1] + 1:
            j = max(k for k, x in enumerate(ii) if x <= i) if any(x <= i for x in ii) else 0; sh = tuple(z[f'shape_{j}'])
            return np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)
    return None
for (key, cls), (n, tag, i) in sorted(best.items()):
    rows = [json.loads(l) for l in open(next(p for p in (f'{N}/t26b/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t26/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t24/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t22/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t19/out/{tag}.trk_rp_{arm}.jsonl') if os.path.exists(p)))]
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, RD)['F']
    bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]
    nm = netmask(tag, i)
    if nm is not None: res[nm] = (0.5 * res[nm] + [127, 0, 127]).astype(np.uint8)
    res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
    k = rows[i]; hold = 'hold' in (k.get('tr') or []); col = (255, 0, 0) if hold else (0, 0, 255)
    if k.get('bb') and not hold: cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), col, 2)
    if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, col, -1)
    cv2.putText(res, f"{arm} {cls} f{i} {k['st']} d{Z['dist'][i]:.1f}m v{Z['speed'][i]:.2f}", (4, 20), 0, 0.45, (255, 255, 255), 1)
    im = cv2.resize(np.hstack([bgr, res]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    p = f'{dd}/{"wrong" if key == "W" else "lost"}_{cls}_{tag}_f{i}_n{n}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
