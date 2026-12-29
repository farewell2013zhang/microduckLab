"""t3/baseline_inview.py RUN.mov.jsonl ...: share of 1 Hz samples (after sim t 28 s) with the mover in the camera view
(truth: half view 13.1 deg around the body heading, <= 20 m, truth view blockers) and distance stats - for runs
without the fake tracker (e.g. t2a: exploring, not following)."""
import sys, json, math, numpy as np
b = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin', 'rb').read(); nl = b.index(b'\n'); h = json.loads(b[:nl])
V = np.frombuffer(b[nl + 1:], np.uint8).reshape(h['h'], h['w'])
def blocked(a, c):
    n = int(max(abs(c[0] - a[0]), abs(c[1] - a[1])) / (h['res'] * .5)) + 1
    for k in range(1, n):
        f = k / n; i = int((a[0] + f * (c[0] - a[0]) - h['x0']) / h['res']); j = int((a[1] + f * (c[1] - a[1]) - h['y0']) / h['res'])
        if 0 <= i < h['w'] and 0 <= j < h['h'] and V[j, i]: return True
    return False
for r in sys.argv[1:]:
    iv, ds = [], []
    for l in open(r):
        f = json.loads(l)
        if f['sim_t'] < 28 or 'mover_geom' not in f['movables']: continue
        m = f['movables']['mover_geom']; t = f['truth']
        d = math.hypot(m[0] - t[0], m[1] - t[1]); a = math.atan2(m[1] - t[1], m[0] - t[0]) - t[2]; a = (a + math.pi) % (2 * math.pi) - math.pi
        iv.append(abs(a) <= math.radians(13.1) and d <= 20 and not blocked(t[:2], m)); ds.append(d)
    ds = np.array(ds)
    print(f"{r.split('/')[-1]}: n {len(iv)} in view {np.mean(iv):.1%}, distance median {np.median(ds):.2f}, within 0.8-5 m {np.mean((ds>=.8)&(ds<=5)):.1%}")
