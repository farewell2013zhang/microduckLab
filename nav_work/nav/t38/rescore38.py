"""t38/rescore38.py DIR ARM: frames_TAG_rp_ARM_v19.npz -> _v38.npz with vis/on recomputed on frames whose truth changed (truth38)."""
import sys, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t38'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from truth38 import truth_v38
from load import load
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; d, arm = sys.argv[1], sys.argv[2]
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f12', 't9f2') for s in (37, 39, 42)]
for tag in RECS:
    f = f'{N}/{d}/frames_{tag}_rp_{arm}_v19.npz'
    if not os.path.exists(f): continue
    Q = dict(np.load(f)); n = len(Q['vis']); Z = {k: v[:n] for k, v in np.load(f'{N}/t38/truth/{tag}.truth38.npz').items() if v.ndim}
    unk = (Z['inview'] > 0) & (Z['amb'] > 0); NPX = Z['npx_v']
    vis = (Z['inview'] > 0) & (NPX >= 40) & ~unk; ch = np.nonzero(Z['npx_v'] != Z['npx_v19'])[0]
    u, v, trk = Q['u'], Q['v'], Q['trk']; on = Q['on'].copy(); F = None
    for i in ch:
        if not trk[i]: continue
        if NPX[i] > 0 and not unk[i]:
            F = F or load(tag, f'{N}/t9/runs')['F']; m = truth_v38(cv2.imread(F['path'][i]), Z, i)[0]
            x0, x1 = int(max(0, u[i] - 25)), int(min(360, u[i] + 26)); y0, y1 = int(max(0, v[i] - 25)), int(min(640, v[i] + 26))
            on[i] = m[y0:y1, x0:x1].any() and (Z['x0'][i] - 60 <= u[i] <= Z['x1'][i] + 60) and (Z['y0'][i] - 60 <= v[i] <= Z['y1'][i] + 60)
        else:
            on[i] = (Z['x0'][i] - 10 <= u[i] <= Z['x1'][i] + 10) and (Z['y0'][i] - 10 <= v[i] <= Z['y1'][i] + 10)
    print(tag, arm, 'changed', len(ch), 'vis flips', int((vis != Q['vis']).sum()), 'on flips', int((on != Q['on']).sum()), 'on->off', int((Q['on'] & ~on).sum()), flush=True)
    Q['vis'] = vis; Q['on'] = on; np.savez(f'{N}/{d}/frames_{tag}_rp_{arm}_v38.npz', **Q)
