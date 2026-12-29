"""t12/vis_12.py VAR...: visible frames split (pooled over the 12 tuning recordings): on target / wrong / not tracked,
not-tracked split by truth target moving (speed>=0.05) vs still (and still > 3 s). Prints one line per VAR."""
import sys, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t12'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
for v in sys.argv[1:]:
    c = np.zeros(6)
    for t in TAGS:
        Fz = np.load(f'{O}/frames_{t}_rp_{v}_v.npz'); Z = np.load(f'{R9}/{t}.truth.npz'); n = len(Fz['trk'])
        vis, trk, on = Fz['vis'], Fz['trk'], Fz['on']; mv = Z['speed'][:n] >= 0.05; st3 = Z['still_s'][:n] > 3
        c += [vis.sum(), (vis & trk & on).sum(), (vis & trk & ~on).sum(), (vis & ~trk & mv).sum(), (vis & ~trk & ~mv & ~st3).sum(), (vis & ~trk & st3).sum()]
    print(f'{v:6s} visible {int(c[0])}: on {100*c[1]/c[0]:.1f}%  wrong {100*c[2]/c[0]:.1f}%  untracked: target moving {100*c[3]/c[0]:.1f}%  still<=3s {100*c[4]/c[0]:.1f}%  still>3s {100*c[5]/c[0]:.1f}%')
