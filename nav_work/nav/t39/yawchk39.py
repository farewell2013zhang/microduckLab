"""t39/yawchk39.py RUNS TAG [TAG...]: mover heading jumps per camera frame. From the T39 mover log (real yaw) when present,
and from rows follow.mover_w (direction of motion over one row step, as the old check)."""
import sys, json, os, numpy as np
runs = sys.argv[1]
for tag in sys.argv[2:]:
    out = [tag]
    ml = f'{runs}/{tag}.mover.txt'
    if os.path.exists(ml):
        M = np.loadtxt(ml, ndmin=2); t = np.arange(M[0, 0], M[-1, 0], 1 / 15)
        y = np.interp(t, M[:, 0], np.unwrap(M[:, 3])); x = np.interp(t, M[:, 0], M[:, 1]); yy = np.interp(t, M[:, 0], M[:, 2])
        dy = np.degrees(np.abs(np.diff(y))); mv = np.hypot(np.diff(x), np.diff(yy)) * 15 > 0.05
        out.append(f'log: frames {len(dy)} max yaw/frame {dy.max():.1f} deg (= {dy.max()*15:.0f} deg/s) jumps>30 {int((dy>30).sum())} moving-min {mv.sum()/15/60:.1f}')
    R = [json.loads(l) for l in open(f'{runs}/{tag}.jsonl')]
    P = [(r['sim_t0'], *r['follow']['mover_w'][:2]) for r in R if (r.get('follow') or {}).get('mover_w')]
    P = np.array(sorted(P)); t = np.arange(P[0, 0], P[-1, 0], 1 / 15)
    x = np.interp(t, P[:, 0], P[:, 1]); yy = np.interp(t, P[:, 0], P[:, 2])
    v = np.hypot(np.diff(x), np.diff(yy)) * 15; h = np.arctan2(np.diff(yy), np.diff(x)); mv = v > 0.1
    hh = h[mv]; d = np.degrees(np.abs((np.diff(hh) + np.pi) % (2 * np.pi) - np.pi))
    out.append(f'rows motion-direction: jumps>30 {int((d>30).sum())} per moving min {(d>30).sum()/(mv.sum()/15/60):.0f}')
    print(' | '.join(out))
