"""t13b/cmp_rp.py: tracker replay (h2 + F1 + A2, offline, tuning recordings t9b 37/39/42) Be7f (T12a base) vs NET: pooled visible
frames on target / wrong / untracked (vis_12 rule), visible-wrong share of tracked-visible (score h), new wrong locks (to_wrong)."""
import sys, json, numpy as np
O12, O13, R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t12', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13b', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
net = sys.argv[1]; tags = ['t9b_l_s37', 't9b_l_s39', 't9b_l_s42']
for name, O, mode in (('Be7f', O12, 'rp_base'), (net, O13, 'rp_' + net)):
    c = np.zeros(6); vw = tv = tw = 0; per = []
    for t in tags:
        Fz = np.load(f'{O}/frames_{t}_{mode}_v.npz'); Z = np.load(f'{R9}/{t}.truth.npz'); n = len(Fz['trk'])
        vis, trk, on = Fz['vis'], Fz['trk'], Fz['on']; mv = Z['speed'][:n] >= 0.05; st3 = Z['still_s'][:n] > 3
        c += [vis.sum(), (vis & trk & on).sum(), (vis & trk & ~on).sum(), (vis & ~trk & mv).sum(), (vis & ~trk & ~mv & ~st3).sum(), (vis & ~trk & st3).sum()]
        h = json.load(open(f'{O}/out/{t}.score_{mode}_v_h.json'))['h']; vw += h['vis_wrong_s']; tv += h['track_vis_s']; tw += h['to_wrong']
        per.append(f"{100 * h['vis_wrong_s'] / max(h['track_vis_s'], 1e-9):.1f}/{h['kept_vis_pct']:.1f}")
    print(f'{name:10s} visible {int(c[0])}: on {100*c[1]/c[0]:.1f}% wrong {100*c[2]/c[0]:.1f}% untracked moving {100*c[3]/c[0]:.1f}% still<=3s {100*c[4]/c[0]:.1f}% still>3s {100*c[5]/c[0]:.1f}% | vis-wrong {100*vw/tv:.1f}% to_wrong {tw} | per rec wrong/kept {per}')
