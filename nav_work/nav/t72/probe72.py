"""t72/probe72.py SET TAG F0 F1 [STEP]: edge-motion verification (lib72) of every detector region (t61e C12_S3+S4 or env IN) per frame.
Prints verdict lines; draws t72/draw/A/<tag>_<f>.jpg: original | segments (green static, red moving, yellow unknown/no match, grey no colour
edge; blue = contact zone / border) with the region id + verdict. Truth green thin outline when available (DRAWT=1)."""
import sys, os, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t72'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t71'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, bg66 as BG, lib71 as L7, lib72 as L2
import numpy as np, cv2
BG.BP['SHO'] = 1
for k, v in [x.split('=') for x in os.environ.get('EP72', '').split(',') if x]: L2.EP[k] = type(L2.EP[k])(eval(v))
st, tag, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); step = int(sys.argv[5]) if len(sys.argv) > 5 else 1
IN = os.environ.get('IN', f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e/out/final/{st}/main1/C12_S3+S4')
OD = os.environ.get('OD', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t72/draw/A'); os.makedirs(OD, exist_ok=True)
clip = C.clip_of(st, tag); H, W = C.H, C.W; SC = 2
FR = {}
for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
    A = pickle.load(open(fn, 'rb'))
    for f, v in A['frames'].items():
        if f0 <= f <= f1: FR[f] = v
COL = dict(static=(0, 220, 0), moving=(0, 0, 255), unk=(0, 230, 230), nocol=(130, 130, 130))
for f in range(f0, f1 + 1, step):
    v = FR.get(f, []); allm = [C.up(p) for _, p in v]
    img = clip.img(f); big = cv2.resize(img, (W * SC, H * SC)); t1 = big.copy()
    for j, (oi, p) in enumerate(v):
        m = allm[j]; ex = np.zeros((H, W), bool)
        for jj, mm in enumerate(allm):
            if jj != j: ex |= mm
        past, fut = L7.side_lags(clip, f, (8, 16))
        R = L2.stat_maps2(clip, f, m, ex, past, fut, keepw=True)
        if R is None: continue
        E = L2.edge_verify(R, f, dbg=True); y0, y1, x0, x1 = R['box']
        print(f, "obj", oi, "area", int(m.sum()), {k: E[k] for k in ("verdict", "mov", "sta", "unk", "ncand", "ang", "drho", "rs")},
              [(s[2], s[3]) for s in E['segs'] if s[2] in ('moving', 'static')][:12], flush=True)
        for (pp, nr) in E['contours']:
            for qq in pp: cv2.circle(t1, (int((qq[0] + x0) * SC), int((qq[1] + y0) * SC)), 1, (255, 120, 0), -1)
        for sg in E['segs']:
            for qq in sg[6]: cv2.circle(t1, (int(qq[0] * SC), int(qq[1] * SC)), 2, COL[sg[2]], -1)
        ys, xs = np.nonzero(m)
        cv2.putText(t1, f'{oi}:{E["verdict"][:3]}', (int(xs.mean()) * SC - 20, int(ys.mean()) * SC), 0, 0.7, (255, 255, 255), 2)
    cv2.putText(big, f'{tag} {f}', (6, 20), 0, 0.6, (255, 255, 255), 2)
    cv2.putText(t1, 'outline: green static, red moving, yellow unk, grey no colour edge, blue untested', (6, 20), 0, 0.4, (255, 255, 255), 1)
    cv2.imwrite(f'{OD}/{tag}_{f}.jpg', np.hstack([big, t1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
