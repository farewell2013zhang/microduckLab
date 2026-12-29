"""t32/try39.py TAG F0 NFR NET [SEED=none|truth|h2]: run 039 (e39) on twin frames F0..F0+NFR, print per-frame state + truth overlap + ms."""
import os, sys, time, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t32')
import e39
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth')
import numpy as np, cv2, common
common.RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
_ld = common.load; common.load = lambda t, runs=common.RUNS: _ld(t, runs)
from truth19 import truth_v19
tag, f0, nf, net = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
Z = dict(np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth/{tag}.truth19.npz'))
E = e39.E39(common.K, net=net)
BC = e39.be7f_cache(tag) if net == 'be7f' else None
for fr in common.frames(tag, f0, f0 + nf):
    i = fr['i']; rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB)
    if BC is not None and i in BC: E.ext = e39.be7f_maps(BC[i])
    t0 = time.perf_counter(); obs = E.step(rgb, fr['rel'], fr['stp'], fr['normal'], fr['height']); ms = (time.perf_counter() - t0) * 1000
    tm = truth_v19(fr['bgr'], Z, i)[0] if Z['inview'][i] > 0 else np.zeros(rgb.shape[:2], bool)
    tr = E.tr; om = tr.object_mask if tr.tracking else None
    ov = None if om is None else round(float((om.astype(bool) & tm).sum() / max(1, om.astype(bool).sum())), 2)
    if str(i) in os.environ.get('DRAW', '').split(','):
        im = fr['bgr'].copy(); sn = e39._SN.get('n')
        cv2.drawContours(im, cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 255, 0), 2)
        if om is not None: cv2.drawContours(im, cv2.findContours(om.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 0, 0), 2)
        if obs.u is not None: cv2.drawMarker(im, (int(obs.u), int(obs.v)), (0, 0, 255), cv2.MARKER_CROSS, 20, 3)
        pans = [fr['bgr'], im]
        if BC is not None and E.ext is not None: pans += [cv2.applyColorMap((E.ext[0] * 255).astype(np.uint8), cv2.COLORMAP_JET)]
        if sn is not None:
            pans += [cv2.applyColorMap((sn.objects(rgb) * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.applyColorMap((sn.last_light * 255).astype(np.uint8), cv2.COLORMAP_JET)]
        cv2.imwrite(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t32/draw/try_{tag}_{net}_f{i}.jpg', np.hstack(pans))
    print(i, obs.state, None if obs.u is None else (round(obs.u), round(obs.v)), 'truth', int(tm.sum()), 'spd %.2f' % Z['speed'][i], 'ov', ov, 'nreg', len(getattr(tr, 'edge_regions', []) or []), 'ncand', len(tr.candidates), 'drop', getattr(tr, 'last_drop', None), 'ms %.0f' % ms, flush=True)
