"""t24/draw23s.py ARM ARMCACHE BASE BASECACHE: slowing/stopping target examples (12 tuning recs). Stop events = target visible, speed drops
to <= 0.1 m/s after > 0.1 and stays <= 0.1 for >= 1.5 s. Per event the frame 1.5 s after the stop (and 2.7 s); picks up to 3 where ARM is on
the target and BASE is not (gain), up to 2 where ARM is off (loss), 1 where both are on. Panels: original | ARM result | BASE result
(green = v19 truth, magenta = raw net mask of the latest net frame, red dot/box = lock, blue = stopped-target hold).
Out t24/draw/stops_ARM/{gain,loss,both}_TAG_fI_s{still}.jpg (x0.5); prints the paths and the event table."""
import sys, os, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
from load import load
from truth19 import truth_v19
arm, acd, base, bcd = sys.argv[1:5]; RD = f'{N}/t9/runs'; dd = f'{N}/t25/draw/stops_{arm}'; os.makedirs(dd, exist_ok=True)
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
pk = lambda *c: next(x for x in c if os.path.exists(x))


def frames(a, tag):
    return np.load(pk(f'{N}/t25/sc/frames_{tag}_rp_{a}_v19.npz', f'{N}/t24/sc/frames_{tag}_rp_{a}_v19.npz', f'{N}/t22/sc/frames_{tag}_rp_{a}_v19.npz', f'{N}/t19/truth/frames_{tag}_rp_{a}_v19.npz'))


def rows(a, tag):
    return [json.loads(l) for l in open(pk(f'{N}/t25/out/{tag}.trk_rp_{a}.jsonl', f'{N}/t24/out/{tag}.trk_rp_{a}.jsonl', f'{N}/t22/out/{tag}.trk_rp_{a}.jsonl', f'{N}/t19/out/{tag}.trk_rp_{a}.jsonl'))]


def netmask(CD, tag, i):
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); ii = [int(z[f'i_{j}']) for j in range(int(z['n']))]
        if ii[0] <= i <= ii[-1] + 1:
            j = max(k for k, x in enumerate(ii) if x <= i) if any(x <= i for x in ii) else 0; sh = tuple(z[f'shape_{j}'])
            return np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)
    return None


def panel(bgr, tm, nm, r, name, txt):
    res = bgr.copy()
    if nm is not None: res[nm] = (0.5 * res[nm] + [127, 0, 127]).astype(np.uint8)
    res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
    hold = 'hold' in (r.get('tr') or []); col = (255, 0, 0) if hold else (0, 0, 255)
    if r.get('bb') and not hold and r['st'] == 'track': cv2.rectangle(res, tuple(r['bb'][:2]), tuple(r['bb'][2:]), col, 2)
    if r.get('u') is not None and r['st'] == 'track': cv2.circle(res, (int(r['u']), int(r['v'])), 6, col, -1)
    cv2.putText(res, f"{name} {r['st']}{' hold' if hold else ''} {txt}", (4, 20), 0, 0.45, (255, 255, 255), 1)
    return res


ev = []
for tag in TAGS:
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); sp = Z['speed']; fa, fb = frames(arm, tag), frames(base, tag)
    n = len(fa['vis']); i = 1
    while i < n:
        if sp[i] <= 0.1 and sp[i - 1] > 0.1:
            j = i
            while j < n and sp[j] <= 0.1: j += 1
            if (j - i) / 15 >= 1.5:
                for ds in (1.5, 2.7):
                    k = i + int(ds * 15)
                    if k < j and fa['vis'][k]: ev.append((tag, k, ds, bool(fa['on'][k]), bool(fb['on'][k]), float(Z['dist'][k])))
            i = j
        else: i += 1
print(f'stop events (frames at 1.5 / 2.7 s, target visible): {len(ev)}; ARM on {sum(e[3] for e in ev)}, BASE on {sum(e[4] for e in ev)}')
for ds in (1.5, 2.7):
    e2 = [e for e in ev if e[2] == ds]
    print(f'  at {ds} s: n {len(e2)} ARM on {sum(e[3] for e in e2)} BASE on {sum(e[4] for e in e2)} ARM-only {sum(e[3] and not e[4] for e in e2)} BASE-only {sum(e[4] and not e[3] for e in e2)}')
pick = [('gain', e) for e in ev if e[3] and not e[4]][:3] + [('loss', e) for e in ev if not e[3]][:2] + [('both', e) for e in ev if e[3] and e[4]][:1]
cache = {}
for kind, (tag, k, ds, on_a, on_b, dist) in pick:
    if tag not in cache:
        Zt = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); cache[tag] = ({x: Zt[x] for x in Zt.files}, load(tag, RD)['F'], rows(arm, tag), rows(base, tag))
    Zt, F, ra, rb = cache[tag]
    bgr = cv2.imread(F['path'][k]); tm = truth_v19(bgr, Zt, k)[0]
    txt = f"f{k} still {ds}s d{dist:.1f}m"
    im = np.hstack([bgr, panel(bgr, tm, netmask(acd, tag, k), ra[k], arm, txt), panel(bgr, tm, netmask(bcd, tag, k), rb[k], base, txt)])
    p = f'{dd}/{kind}_{tag}_f{k}_s{ds}.jpg'; cv2.imwrite(p, cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
