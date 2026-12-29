"""t43/diag43b.py [K]: T43b diagnosis (user 2026-12-18): why does the colour-edge test call WRONG locks 'move' on slow frames?
Data: twin NEW 12 EMO=log replays (rows == c3c), frame labels t28/sc/frames_TAG_rp_c3c_v38.npz (trk & on = right, trk & ~on = wrong).
Slow = logged camera turn w < 30 deg/s. Verdict = em43 setting (MF 0.2, NMIN 3, LAGREE 1, NBG 20).
Prints: per class (right / wrong) on slow frames, which lag fired 'move', camera translation over that lag, noise tm, background count.
Draws K wrong-'move' cases (one per lock id, longest first): left original | middle result (green truth, red lock box) | right tested
edges (magenta moving, cyan still, yellow parallax-wide, grey occluder) + per-lag text. Out t43/draw/diag_wmove_TAG_fI.jpg."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); sys.path.insert(0, f'{N}/t38'); sys.path.insert(0, f'{N}/t36')
import ana43 as A, gate43 as G, draw43 as D
from truth38 import truth_v38
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
P = dict(G.P_DEF); P.update(MF=0.2, NMIN=3, LAGREE=1, NBG=20)
LAGS = (2, 5, 10, 15)
stats = {'right': [], 'wrong': []}; cand = []
for t in A.tags('new'):
    z = np.load(f'{N}/t28/sc/frames_{t}_rp_c3c_v38.npz'); on, trk = z['on'].astype(bool), z['trk'].astype(bool)
    Cr = np.load(f'{N}/t19/res/rs_{t}.npz')['Cr']
    for l in open(f'{N}/t43/out/{t}.emo_log.jsonl'):
        r = json.loads(l); i = r['i']
        if r.get('ev') is None or r['w'] is None or r['w'] >= 30 or i >= len(on) or not trk[i]: continue
        v, why = G.verdict(dict(ev=r['ev'], fd=r.get('fd')), P)
        cls = 'right' if on[i] else 'wrong'
        lg = r['ev'].get('lags') or []
        fired = [LAGS[k] for k, x in enumerate(lg) if x is not None and x[10] >= P['NBG'] and x[5] >= P['NMIN']
                 and x[0] / max(x[0] + x[1] + x[2], 1e-6) >= P['MF']]
        tr = {L: float(np.linalg.norm(Cr[i] - Cr[max(i - L, 0)])) * 100 for L in LAGS}
        stats[cls].append(dict(v=v, fired=fired, tr=tr, tm=[x[9] if x else None for x in lg], nbg=[x[10] if x else None for x in lg]))
        if cls == 'wrong' and v == 'move': cand.append((t, r['id'], i, fired, tr, r['w']))
for cls, S in stats.items():
    n = len(S); mv = [s for s in S if s['v'] == 'move']
    print(f'{cls}: slow tracked frames {n}, move {len(mv)} ({100 * len(mv) / max(n, 1):.0f} %)')
    if not mv: continue
    for L in LAGS:
        f = [s for s in mv if L in s['fired']]
        print(f'  lag {L:2d} fired in {100 * len(f) / len(mv):4.0f} % of move frames; camera moved median {np.median([s["tr"][L] for s in f]) if f else 0:.1f} cm')
    only1 = sum(len(s['fired']) == 1 for s in mv); print(f'  exactly one lag fired: {100 * only1 / len(mv):.0f} %; only the longest lag: {100 * sum(s["fired"] == [15] for s in mv) / len(mv):.0f} %')
# one picture per wrong lock id (the lock's middle wrong-move frame), locks with most wrong-move frames first
by = {}
for c in cand: by.setdefault((c[0], c[1]), []).append(c)
pick = sorted(by.values(), key=len, reverse=True)[:K]
os.makedirs(f'{N}/t43/draw', exist_ok=True)
for grp in pick:
    t, lid, i, fired, tr, w = grp[len(grp) // 2]
    rows = D.rows(t, 'c3c'); ra = rows[i]; bgr = cv2.imread(f'{N}/t9/runs/{t}_frames/{i:06d}.jpg')
    Z = {k: v for k, v in np.load(f'{N}/t38/truth/{t}.truth38.npz').items() if v.ndim}
    res = bgr.copy()
    Tm = truth_v38(bgr, Z, i)[0] if Z['inview'][i] > 0 else None
    if Tm is not None:
        cs, _ = cv2.findContours(Tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(res, cs, -1, (0, 255, 0), 2)
    b = ra.get('bb') or [0, 0, 1, 1]; cv2.rectangle(res, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
    msk = np.zeros(bgr.shape[:2], bool); msk[b[1]:b[3] + 1, b[0]:b[2] + 1] = True
    pan, etxt, ev = D.edges_panel(t, i, msk, 0.5)
    img = np.concatenate([bgr, res, pan], 1)
    lines = [f'{t} f{i} lock id{lid} WRONG, judged move on {len(grp)} slow frames; turn {w:.0f} deg/s',
             'fired lags ' + ','.join(str(x) for x in fired) + ' | camera moved cm: ' + ' '.join(f'{L}:{tr[L]:.1f}' for L in LAGS),
             etxt[:95], 'green truth, red lock box; magenta moving, cyan still, yellow wide, grey occluder']
    for k, l in enumerate(lines): cv2.putText(img, l[:100], (4, 14 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    p = f'{N}/t43/draw/diag_wmove_{t}_f{i}.jpg'
    if not os.path.exists(p): cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(p, f'({len(grp)} frames)')
