"""t39/draw39.py: lost frames TURNDEF td4520 causes on the NEW 12 (fk frames: c3m3 on target, arm deferred). Longest 3 segments (different
recs): middle frame drawn original | result (green = truth box, red cross = the hidden lock, text = camera turn deg/s, defer age)."""
import sys, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7')
import fair36 as F
from load import load
segs = []; tot = 0
for a in ('b', 'f1', 'f2', 'f12'):
    for s in (37, 39, 42):
        t = f't9n{a}_l_s{s}'
        B = np.load(f'{N}/t28/sc/frames_{t}_rp_c3c_v38.npz'); A = np.load(f'{N}/t28/sc/frames_{t}_rp_td4520_v38.npz')
        sp = np.load(f'{N}/t19/truth/{t}.truth19.npz')['speed'][:len(B['vis'])]
        k3, fk, fk2, mov = F.masks(B['vis'].astype(bool), sp)
        lost = fk & B['on'].astype(bool) & ~A['on'].astype(bool); tot += lost.sum()
        i = 0
        while i < len(lost):
            if lost[i]:
                j = i
                while j + 1 < len(lost) and lost[j + 1]: j += 1
                segs.append((j - i + 1, t, i, j)); i = j + 1
            else: i += 1
segs.sort(reverse=True); print('lost fk frames', tot, 'segments', len(segs), 'top', segs[:6])
done = set(); out = []
for L, t, i, j in segs:
    if t in done or len(out) == 3: continue
    done.add(t); m = (i + j) // 2
    rows = [json.loads(l) for l in open(f'{N}/t28/out/{t}.trk_rp_td4520.jsonl')]
    Z = np.load(f'{N}/t38/truth/{t}.truth38.npz'); Fr = load(t, f'{N}/t9/runs')['F']
    img = cv2.imread(Fr['path'][m]); r = img.copy()
    cv2.rectangle(r, (int(Z['x0'][m]), int(Z['y0'][m])), (int(Z['x1'][m]), int(Z['y1'][m])), (0, 255, 0), 2)
    cv2.drawMarker(r, (int(rows[m]['u']), int(rows[m]['v'])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
    k = m
    while k > 0 and rows[k - 1]['st'] == 'defer': k -= 1
    cv2.putText(r, f"deferred {(m - k) / 15:.1f}s turn {rows[m]['tw']:.0f}dps", (4, 20), 0, 0.5, (0, 0, 255), 2)
    cv2.putText(r, f"seg {L} fr", (4, 40), 0, 0.5, (0, 0, 255), 2)
    fn = f'{N}/t39/draw/lost_{t}_f{m}.jpg'; cv2.imwrite(fn, np.hstack([img, r])); out.append(fn); print(fn, 'turn', rows[m]['tw'], 'dist', round(float(Z['dist'][m]), 2))
