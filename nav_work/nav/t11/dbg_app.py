"""t11/dbg_app.py TAG RUNS SUF F0 F1: design 055 T11 debugging drawing - re-reads replay rows t11/out/TAG.trk_SUF.jsonl and the
recording, and for frames F0..F1 draws original | tracker box (magenta) + lock point; the rows' app info printed.
Uses the net masks stored nowhere, so it only shows the tracker output; per-blob scores come from DBG rows if present."""
import sys, json, cv2, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import common
tag, runs, suf, f0, f1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
common.RUNS = runs; _ld = common.load; common.load = lambda t, r=runs: _ld(t, r)
K = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t11/out/{tag}.trk_{suf}.jsonl')]
tiles = []
for fr in common.frames(tag, f0, f1 + 1):
    i = fr['i']; k = K[i]; im = fr['bgr'].copy(); out = im.copy()
    if k['bb']: x0, y0, x1, y1 = k['bb']; cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 255), 2)
    if k['u'] is not None: cv2.drawMarker(out, (int(k['u']), int(k['v'])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
    cv2.putText(out, f"f{i} {k['st']} app{k.get('app')} {k.get('al')} m{k['misses']}", (4, 16), 0, 0.45, (0, 0, 255), 1)
    tiles.append(np.hstack([im, out]))
    print(i, k['st'], k.get('app'), k.get('al'), k['misses'], k['bb'], k['path'])
o = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t11/draw/dbg_{tag}_{suf}_{f0}_{f1}.jpg'
cv2.imwrite(o, cv2.resize(np.vstack(tiles), None, fx=0.5, fy=0.5)); print(o)
