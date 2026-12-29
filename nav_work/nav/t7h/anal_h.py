"""t7h/anal_h.py MODE: per-frame classes of the hidden (predicting) tracking frames from frames_TAG_MODE.npz:
episode = maximal 'track' run; for each hidden frame: 'after_on' (this episode was on the mover at some earlier frame) or 'never_on';
plus time since the last on frame. Sanity: herr on visible on frames."""
import sys, numpy as np
mode = sys.argv[1]
for tag in ['t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9']:
    z = np.load(f'frames_{tag}_{mode}.npz'); trk, vis, on, herr, coast, offi = (z[k] for k in ('trk', 'vis', 'on', 'herr', 'coast', 'offi'))
    n = len(trk); hid = trk & ~vis; bad = hid & ~(herr <= 10)
    after = np.zeros(n, bool); since = np.full(n, np.nan); seen = False; last = -1
    for i in range(n):
        if not trk[i]: seen = False; continue
        if on[i]: seen = True; last = i
        if seen and hid[i]: after[i] = True; since[i] = (i - last) / 16.67
    fps = 16.67
    print(tag, 'herr vis&on p50/p90 %.1f/%.1f' % tuple(np.nanpercentile(herr[vis & on], [50, 90])),
          '| hid %.0fs: after_on %.0fs (ok %.0f%%, p50 %.0f deg, since p50 %.1fs) never_on %.0fs (ok %.0f%%) | bad: after_on %.0fs never_on %.0fs | vis_wrong %.0fs'
          % (hid.sum() / fps, (hid & after).sum() / fps, 100 * (hid & after & (herr <= 10)).sum() / max((hid & after).sum(), 1),
             np.nanmedian(herr[hid & after]) if (hid & after).any() else -1, np.nanmedian(since[hid & after]) if (hid & after).any() else -1,
             (hid & ~after).sum() / fps, 100 * (hid & ~after & (herr <= 10)).sum() / max((hid & ~after).sum(), 1),
             (bad & after).sum() / fps, (bad & ~after).sum() / fps, (trk & vis & ~on).sum() / fps))
    a = hid & after
    for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 99)):
        m = a & (since >= lo) & (since < hi)
        if m.any(): print('   since %.1f-%.0fs: %.1fs ok %.0f%% p50 %.0f' % (lo, hi, m.sum() / fps, 100 * (herr[m] <= 10).mean(), np.median(herr[m])))
