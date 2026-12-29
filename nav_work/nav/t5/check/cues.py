"""T5 ToF cues: distance from each new cue (odometry point -> world via the frame's odom/truth pair) to the mover truth"""
import json, glob, numpy as np
def tow(od, tr, p):
    c, s = np.cos(od[2]), np.sin(od[2]); dx, dy = p[0] - od[0], p[1] - od[1]
    bx, by = c * dx + s * dy, -s * dx + c * dy
    C, S = np.cos(tr[2]), np.sin(tr[2])
    return np.array([tr[0] + C * bx - S * by, tr[1] + S * bx + C * by])
allD = []
for fn in sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl')):
    if fn.count('.') > 1: continue
    D = []; nc = 0; prev = None; cue_frames = 0; lbl = 0
    for l in open(fn):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); f = r.get('follow') or {}; t5 = f.get('t5') or {}
        if (f.get('srch') or {}).get('lbl') == 'cue': lbl += 1
        c = t5.get('cue'); n = t5.get('n_cue', 0)
        if c and n != prev and f.get('mover_w'):
            pw = tow(r['odom'], r['truth'], c); D.append(np.hypot(*(pw - np.array(f['mover_w']))))
        prev = n
    allD += D
    print(fn.split('/')[-1], 'cues', len(D), 'dist to mover (m):', [round(x, 2) for x in D], 'search frames labelled cue', lbl)
allD = np.array(allD); print('all: n', len(allD), 'within 0.3 m %d, within 0.6 m %d, > 1 m %d' % ((allD < 0.3).sum(), (allD < 0.6).sum(), (allD > 1).sum()))
