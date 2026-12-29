"""t34/drawl27.py SEEDS: T26c drawings (original | result; green = truth target, red = lock box/point) for the s3 arm t34v:
the longest wrong-lock run (tracked and not on the target, truth v19) and the longest lost-kept run (target visible, not kept, not still
>= 3 s) over all v3 runs, plus one case where v3 is worse than base (seed with the largest kept3 loss v3 - base, else the largest AW/trk
gain): its longest lost-kept run (kept3 loss) or wrong-lock run (AW gain). Panels: 6 frames before | start | +10 (+ middle).
Out t34/draw/*.jpg, list in res/draw26c.txt."""
import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from load import load
from truth_8 import truth_v
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'; RD = f'{O}/runs'
S = [int(x) for x in sys.argv[1].split(',')]


def runs(b):
    out = []; i = 0
    while i < len(b):
        if b[i]:
            j = i
            while j < len(b) and b[j]: j += 1
            out.append((j - i, i)); i = j
        else: i += 1
    return out


def masks(tag):
    Q = np.load(f'{O}/truth/frames_{tag}_live_v19.npz'); Tz = np.load(f'{O}/truth/{tag}.truth19.npz'); n = len(Q['vis'])
    sp, tt = Tz['speed'][:n], Tz['sim_t'][:n]; ss = np.zeros(n); t0 = None
    for i in range(n):
        if sp[i] <= 0.1: t0 = tt[i] if t0 is None else t0; ss[i] = tt[i] - t0
        else: t0 = None
    Q = dict(Q); Q['m3'] = Q['vis'] & (ss < 3.0)
    return Q['trk'] & ~Q['on'], Q['m3'] & ~Q['on'], Q


def draw(tag, a, n, name):
    K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')]
    Z = np.load(f'{RD}/{tag}.truth.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, RD)['F']; pan = []
    for j in (max(0, a - 6), a, min(len(F['path']) - 1, a + 10), min(len(F['path']) - 1, a + n // 2)):
        bgr = cv2.imread(F['path'][j]); res = bgr.copy(); tm = truth_v(bgr, Z, j)[0]
        res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8); lab = f'f{j}'
        if j < len(K):
            k = K[j]
            if k.get('bb') and k['st'] == 'track': cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (0, 0, 255), 2)
            if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, (0, 0, 255), -1)
            lab += f" {k['st']} {str(k.get('path', ''))[:4]} sf{(k.get('sf') or ['-'])[0]}"
        cv2.putText(res, lab, (4, 20), 0, 0.5, (255, 255, 255), 1); pan.append(np.hstack([bgr, res]))
    im = cv2.resize(np.vstack([np.hstack(pan[:2]), np.hstack(pan[2:])]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    p = f'{O}/draw/{name}_{tag}_f{a}_n{n}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(name, p, flush=True)


W, L = [], []
for s in S:
    tag = f't34v_l_s{s}'
    if not os.path.exists(f'{O}/truth/frames_{tag}_live_v19.npz') or not os.path.isdir(f'{RD}/{tag}_frames'): continue
    w, l, _ = masks(tag); W += [(n, i, tag) for n, i in runs(w)]; L += [(n, i, tag) for n, i in runs(l)]
if W: n, i, t = max(W); draw(t, i, n, 'tv5on_longest_wronglock')
if L: n, i, t = max(L); draw(t, i, n, 'tv5on_longest_lostkept')
# worse case
best = None
for s in S:
    b, v = f't34b_l_s{s}', f't34v_l_s{s}'
    if not all(os.path.exists(f'{O}/truth/frames_{x}_live_v19.npz') for x in (b, v)) or not os.path.isdir(f'{RD}/{v}_frames'): continue
    wb, lb, Qb = masks(b); wv, lv, Qv = masks(v)
    k3 = lambda Q, l: 100 * (1 - l.sum() / max(1, Q['m3'].sum()))
    dk = k3(Qv, lv) - k3(Qb, lb); da = 100 * wv.sum() / max(1, Qv['trk'].sum()) - 100 * wb.sum() / max(1, Qb['trk'].sum())
    for kind, d in (('kept3', -dk), ('aw', da)):
        if d > 0 and (best is None or (kind == 'kept3' and best[0] == 'aw') or (kind == best[0] and d > best[1])): best = (kind, d, s)
    print(f's{s} dkept3~{dk:+.1f} dAW/trk {da:+.1f}')
if best:
    kind, d, s = best; v = f't34v_l_s{s}'; wv, lv, _ = masks(v)
    n, i = max(runs(lv if kind == 'kept3' else wv)); draw(v, i, n, f'tv5on_worse_{kind}_by{d:.1f}')
else: print('no seed where v3 is worse')
