"""t40/draw40.py ARM: lost fair-keep frames the BSCORE arm causes (fk frame, c3m3 on target, arm hides the lock) on the new and old twin 12.
Longest 3 segments per set (different recordings): middle frame drawn original | result (green = truth box, red cross = hidden lock,
text = lock route, age at the frame, p(right) max over ages 0..15 vs threshold, camera turn). The arm makes no new wrong frames (output only)."""
import sys, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7'); sys.path.insert(0, f'{N}/t40')
import fair36 as F, fit40 as FT
from load import load
arm = sys.argv[1]; mod, thr = open(f'{N}/t40/res/select.txt').read().split(); thr = float(thr); M = json.load(open(f'{N}/t40/res/model_{mod}.json'))
for setname in ('new', 'old'):
    segs = []; tot = 0
    for t in FT.tags(setname):
        B = np.load(f'{N}/t28/sc/frames_{t}_rp_c3c_v38.npz'); A = np.load(f'{N}/t28/sc/frames_{t}_rp_{arm}_v38.npz')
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
    segs.sort(reverse=True); print(setname, 'lost fk frames', tot, 'segments', len(segs), 'top', segs[:6], flush=True)
    done = set(); n = 0
    for L, t, i, j in segs:
        if t in done or n == 3: continue
        done.add(t); n += 1; m = (i + j) // 2
        rows = [json.loads(l) for l in open(f'{N}/t40/out/{t}.trk_rp_{arm}.jsonl')]
        z = np.load(f'{N}/t40/out/{t}.bslog.npz'); lid = rows[m]['id']; sel = z['id'] == lid; p = FT.predict(M, z['x'][sel])
        k = m
        while k > 0 and rows[k - 1]['st'] == 'defer' and rows[k - 1]['id'] == lid: k -= 1
        Z = np.load(f'{N}/t38/truth/{t}.truth38.npz'); Fr = load(t, f'{N}/t9/runs')['F']
        img = cv2.imread(Fr['path'][m]); r = img.copy()
        cv2.rectangle(r, (int(Z['x0'][m]), int(Z['y0'][m])), (int(Z['x1'][m]), int(Z['y1'][m])), (0, 255, 0), 2)
        if rows[m]['u'] is not None: cv2.drawMarker(r, (int(rows[m]['u']), int(rows[m]['v'])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
        tw = z['x'][sel][:, 7].max() * 100
        cv2.putText(r, f"{z['kind'][sel][0]} lock hidden {(m - k) / 15:.1f}s", (4, 20), 0, 0.5, (0, 0, 255), 2)
        cv2.putText(r, f"p max {p.max():.2f} < thr {thr:.2f}", (4, 40), 0, 0.5, (0, 0, 255), 2)
        cv2.putText(r, f"turn max {tw:.0f} dps, seg {L} fr", (4, 60), 0, 0.5, (0, 0, 255), 2)
        fn = f'{N}/t40/draw/lost_{t}_f{m}.jpg'; cv2.imwrite(fn, np.hstack([img, r]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(fn, 'kind', z['kind'][sel][0], 'p0', round(float(p[0]), 2), 'pmax', round(float(p.max()), 2), 'turn', round(float(tw)), 'dist', round(float(Z['dist'][m]), 2), flush=True)
