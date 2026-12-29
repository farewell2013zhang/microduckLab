"""t12b/clip_12b.py LABEL TRKPAT FZPAT TRUTHPAT MODE(trk|lr|any) TAG...: border-cut share = tracked-visible frames whose tracker box touches the left/right
image border (x0<2 or x1>358, as t8/why_8c) + visible-wrong on cut / uncut frames + kept-visible + tracked-visible count.
TRKPAT / FZPAT contain {tag}. Prints one line per tag and a pooled line."""
import sys, json, numpy as np
lab, TP, FP, RP, MODE = sys.argv[1:6]; P = np.zeros(6)
for tag in sys.argv[6:]:
    Z = np.load(FP.format(tag=tag)); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
    K = [json.loads(l) for l in open(TP.format(tag=tag))][:n]
    cutT = np.array([bool(k.get('bb')) and (k['bb'][0] < 2 or k['bb'][2] > 358) for k in K] + [False] * (n - len(K)))
    TR = np.load(RP.format(tag=tag)); x0, x1, y0, y1 = (TR[k][:n] for k in ('x0', 'x1', 'y0', 'y1'))
    with np.errstate(invalid='ignore'):
        cut = {'trk': cutT, 'lr': (x0 < 2) | (x1 > 358), 'any': (x0 < 2) | (x1 > 358) | (y0 < 2) | (y1 > 638)}[MODE]
    tv = trk & vis; a = np.array([tv.sum(), (tv & cut).sum(), (tv & cut & ~on).sum(), (tv & ~cut & ~on).sum(), vis.sum(), (vis & on).sum()], float); P += a
    print(f"{lab} {tag}: TV {a[0]:.0f} cut {100*a[1]/max(a[0],1):.1f}% | vw cut {100*a[2]/max(a[1],1):.1f}% uncut {100*a[3]/max(a[0]-a[1],1):.1f}% all {100*(a[2]+a[3])/max(a[0],1):.1f}% | kept {100*a[5]/max(a[4],1):.1f}%")
print(f"{lab} POOLED: TV {P[0]:.0f} cut {100*P[1]/P[0]:.1f}% | vw cut {100*P[2]/max(P[1],1):.1f}% uncut {100*P[3]/max(P[0]-P[1],1):.1f}% all {100*(P[2]+P[3])/P[0]:.1f}% | kept {100*P[5]/P[4]:.1f}% (V {P[4]:.0f})")
