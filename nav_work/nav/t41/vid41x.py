"""t41/vid41x.py: 5 clips of slow-camera (<30 deg/s) fair-keep frames where c3m3 is on target but the labeller v6 is not
(user 2026-12-17). Panels: original + c3m3 lock (cyan circle = on, red = wrong) | labeller result (truth green, label red) | cue map.
Segment +-3 s; one per recording, longest runs; H.264 avc1 10 fps, read back."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t41')
import draw41 as D
segs = []
for tag in [f't9n{a}_l_s{s}' for a in ('b', 'f1', 'f2', 'f12') for s in (37, 39, 42)]:
    z = np.load(f'res/ev_v6_{tag}.npz'); m = z['fk'] & (z['rate'] < 30) & z['c_on'] & ~(z['rp'] & np.isin(z['state'], (1, 2)))
    i = 0; n = len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and (m[j] or m[min(j + 1, n - 1)] or m[min(j + 3, n - 1)]): j += 1
            segs.append((int(m[i:j].sum()), tag, i, j)); i = j
        else: i += 1
segs.sort(reverse=True); pick = []; used = set()
for s in segs:
    if s[1] not in used: pick.append(s); used.add(s[1])
    if len(pick) == 5: break
os.makedirs('vid', exist_ok=True); tmpj = 'vid/.f.jpg'
for cnt, tag, a, b in pick:
    lb = np.load(f'out/v6/{tag}.lab.npz'); n = len(lb['state'])
    rows = [json.loads(l) for l in open(f'{N}/t28/out/{tag}.trk_rp_c3c.jsonl')]
    z = np.load(f'res/ev_v6_{tag}.npz')
    f0, f1 = max(0, a - 45), min(n, b + 45); name = f'x41_{tag}_f{f0}-{f1}'; dst = f'vid/{name}.mp4'; tmp = f'vid/.{name}.tmp.mp4'
    assert not os.path.exists(dst)
    vw = None
    for i in range(f0, f1):
        D.frame('out/v6', tag, i, tmpj); im = cv2.imread(tmpj); r = rows[i]
        if r['st'] == 'track' and r.get('u') is not None:
            col = (255, 255, 0) if z['c_on'][i] else (0, 0, 255)
            cv2.circle(im, (int(r['u']), int(r['v']) + (im.shape[0] - 640) if im.shape[0] > 640 else int(r['v'])), 14, col, 3)
        txt = 'c3m3: ' + ('ON' if z['c_on'][i] else ('WRONG' if r['st'] == 'track' else 'no lock'))
        cv2.putText(im, txt, (6, im.shape[0] - 12), 0, 0.7, (255, 255, 0) if z['c_on'][i] else (0, 0, 255), 2)
        if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'avc1'), 10, (im.shape[1], im.shape[0]))
        vw.write(im)
    vw.release(); os.rename(tmp, dst)
    cap = cv2.VideoCapture(dst); k = 0
    while cap.read()[0]: k += 1
    print(dst, 'missed fk frames', cnt, 'seg', a, b, 'written', f1 - f0, 'read', k, im.shape)
os.remove(tmpj)
