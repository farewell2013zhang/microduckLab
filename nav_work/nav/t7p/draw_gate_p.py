"""t7p/draw_gate_p.py TAG [N]: 'starved' frames of a T7p online run - net frame, mover visible (truth), tracker not locked, the
gate blocked every blob (reason sacc / nm / ban). Draws N examples spread over the run, previous frame | this frame, truth box
green, gate info as text -> t7p/draw_TAG_live/starved_fI.jpg."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load
R = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/runs'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p'
tag = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
D = load(tag, R); F = D['F']; T = np.load(f'{R}/{tag}.truth.npz'); Z = np.load(f'{O}/frames_{tag}_live.npz')
L = [json.loads(l) for l in open(f'{R}/{tag}.trk_live.jsonl')]
idx = {}
for i, x in enumerate(L):
    g = x.get('gate')
    if x.get('skip') or not x.get('net') or not g or not Z['vis'][i] or Z['trk'][i] or g['n'] == 0 or g['ok'] > 0: continue
    k = 'sacc' if 'sacc' in g['why'] else ('nm' if 'nm' in g['why'] else 'ban')
    idx.setdefault(k, []).append(i)
for k, ii in idx.items():
    print(k, len(ii), 'frames')
    for i in [ii[j] for j in np.linspace(0, len(ii) - 1, min(N, len(ii))).astype(int)]:
        def pan(j, t):
            im = cv2.imread(F['path'][j]).copy()
            cv2.rectangle(im, (int(T['x0'][j]), int(T['y0'][j])), (int(T['x1'][j]), int(T['y1'][j])), (0, 255, 0), 2)
            cv2.putText(im, t, (4, 16), 0, 0.45, (0, 255, 255), 1); return im
        g = L[i]['gate']
        p = f'{O}/draw_{tag}_live/starved_{k}_f{i}.jpg'
        cv2.imwrite(p, np.vstack([pan(max(i - 1, 0), 'before'), pan(i, f"STARVED {k}: blobs {g['n']} ok 0 rate {g['rate']} dps")]))
        print(' ', p)
