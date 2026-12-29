"""figures (cv2): (1) per-node error over time t4d (blue) vs t5d (red) for u_s9 and l_s13, loop-edge nodes marked;
(2) ToF-cue lures: search aimed at a cue while the mover moved elsewhere unseen (t5d_l_s13 t251-270, t5d_u_s11 t237-266)"""
import json, sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/check')
from edges import run
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/check/'
R5 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/'; R4 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t4/runs/'
W, H = 600, 300
panels = []
for s in ['u_s9', 'l_s13']:
    im = np.full((H, W, 3), 255, np.uint8)
    X = lambda t: int(40 + t / 680 * (W - 50)); Y = lambda e: int(H - 30 - e / 25 * (H - 60))
    for e in range(0, 26, 5):
        cv2.line(im, (40, Y(e)), (W - 10, Y(e)), (225, 225, 225), 1); cv2.putText(im, f'{e}', (5, Y(e) + 4), 0, 0.4, (0, 0, 0), 1)
    for fn, lab, c, dy in [(f'{R4}t4d_{s}.jsonl', 't4d', (200, 80, 0), 0), (f'{R5}t5d_{s}.jsonl', 't5d', (0, 0, 220), 6)]:
        ef, bad, nt, S = run(fn, verbose=False)
        pts = [(X(t), Y(e * 100)) for t, e in zip(nt, ef)]
        for p, q in zip(pts[:-1], pts[1:]): cv2.line(im, p, q, c, 1)
        for p in pts: cv2.circle(im, p, 3, c, -1)
        lp = {e['a'] for e in S['edges'] if e['loop']} | {e['b'] for e in S['edges'] if e['loop']}
        for k in lp: cv2.line(im, (X(nt[k]), H - 22 + dy), (X(nt[k]), H - 18 + dy), c, 2)
        cv2.putText(im, f"{lab}: {sum(e['loop'] for e in S['edges'])} loops, mean {ef.mean()*100:.1f} max {ef.max()*100:.1f} cm", (300, 20 + dy * 3), 0, 0.42, c, 1)
    cv2.putText(im, f'{s} node error (cm) vs t (s, 0-680); ticks at bottom = nodes in a loop edge', (40, 50), 0, 0.4, (0, 0, 0), 1)
    panels.append(im)
cv2.imwrite(O + 'node_error_u_s9_l_s13.png', np.hstack(panels))
b = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin', 'rb').read(); nl = b.index(b'\n'); hd = json.loads(b[:nl]); C = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd['h'], hd['w'])
panels = []
for run_, t0, t1 in [('t5d_l_s13', 251, 270), ('t5d_u_s11', 237, 266)]:
    F = [json.loads(l) for l in open(f'{R5}{run_}.jsonl') if l.startswith('{"d_odom')]
    seg = [r for r in F if t0 <= r['t'] <= t1]
    M = np.array([r['follow']['mover_w'] for r in seg]); P = np.array([r['truth'][:2] for r in seg])
    cx, cy = np.vstack([M, P]).mean(0); half = 3.5; S_ = 80; N_ = int(2 * half * S_)
    im = np.full((N_, N_, 3), 255, np.uint8)
    T = lambda x, y: (int((x - cx + half) * S_), int(N_ - (y - cy + half) * S_))
    jj, ii = np.nonzero(C)
    for j, i in zip(jj, ii):
        x = hd['x0'] + (i + 0.5) * hd['res']; y = hd['y0'] + (j + 0.5) * hd['res']
        if abs(x - cx) < half and abs(y - cy) < half: cv2.circle(im, T(x, y), max(1, int(hd['res'] * S_ / 2)), (170, 170, 170), -1)
    for r in seg[::5]:
        f = r['follow']
        if (f.get('srch') or {}).get('lbl') == 'cue' and f.get('aim') is not None:
            th = f['aim'] - r['odom'][2] + r['truth'][2]
            cv2.line(im, T(*r['truth'][:2]), T(r['truth'][0] + 3 * np.cos(th), r['truth'][1] + 3 * np.sin(th)), (0, 0, 230), 1)
    for p, q in zip(M[:-1], M[1:]): cv2.line(im, T(*p), T(*q), (0, 140, 255), 3)
    for p in P[::3]: cv2.circle(im, T(*p), 3, (0, 0, 0), -1)
    iv = np.mean([r['follow']['in_view'] for r in seg])
    cv2.putText(im, f'{run_} t {t0}-{t1} s: search label "cue" all along; mover in view {iv:.0%}', (5, 18), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(im, 'orange mover truth, black robot, red head aim at the cue (3 m), grey view blockers', (5, 38), 0, 0.45, (0, 0, 0), 1)
    panels.append(im)
cv2.imwrite(O + 'cue_lure.png', np.hstack(panels)); print('ok')
