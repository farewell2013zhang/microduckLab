"""t61/dr4.py CDIR OUTDIR KIND [MAX]: draw S4 detections and S4 rejections of the chunk outputs in CDIR (S4 objects from the chunk logs,
rejections from s4rej_*.pkl) as original | result. KIND yard (truth class maps under TD/truth, TD env, default t61) | sim (t59 truth) | none.
Detection: magenta outline + hatch = the S4 region at its appearance frame (+ green truth, blue neutral). Rejection: yellow outline = the
rejected blob, reason printed. At most MAX (default 40) of each, spread over the list."""
import sys, os, glob, pickle, re
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t60')
from draw60 import unpack, half, panel
cdir, od, kind = sys.argv[1], sys.argv[2], sys.argv[3]; MX = int(sys.argv[4]) if len(sys.argv) > 4 else 40
TD = os.environ.get('TD', f'{N}/t61'); os.makedirs(od, exist_ok=True)
def img_of(tag, f):
    for r in (f'{TD}/root', f'{N}/t59/root', f'{N}/t60/root', N):
        p = f'{r}/t53/runs/{tag}_frames/{f:06d}.jpg'
        if os.path.exists(p): return cv2.imread(p)
    return np.zeros((640, 360, 3), np.uint8)
def truth(tag, f):
    z = np.zeros((320, 180), bool)
    if kind == 'yard':
        cl = cv2.imread(f'{TD}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
        if cl is not None: return half(cl >= 10), half((cl >= 1) & (cl <= 3))
    if kind == 'sim':
        sys.path.insert(0, f'{N}/t59'); import sc59, truth59 as TR, lk51 as LK, render44 as R4, ref46 as M
        S = TR.seg(tag); clip = M.Clip(tag); return LK.truth_half(S, clip.Z, f, R4), z
    return z, z
det = []
for fn in sorted(glob.glob(f'{cdir}/*.pkl')):
    if os.path.basename(fn).startswith('s4rej'): continue
    c = pickle.load(open(fn, 'rb'))
    for l in c['logs']:
        m = re.match(r'S4 object (\d+): appeared at (\d+) \((\d+) px\), held (\d+)-(\d+)', l)
        if m: det.append((c['tag'], int(m.group(2)), int(m.group(1)), c, l))
rej = []
for fn in glob.glob(f'{cdir}/s4rej_*.pkl'): rej += pickle.load(open(fn, 'rb'))
def pick(L): return [L[i] for i in np.linspace(0, len(L) - 1, min(MX, len(L))).astype(int)] if L else []
for tag, f, oi, c, l in pick(det):
    regs = [unpack(p) for o, p in c['frames'].get(f, []) if o == oi]; tm, ne = truth(tag, f)
    cv2.imwrite(f'{od}/S4det_{tag}_{f:06d}.jpg', panel(img_of(tag, f), regs, tm, ne, [], [f'{tag} f{f}', 'S4 detection (appeared)', l[-40:]]))
for tag, f, mp, why in pick(rej):
    m = unpack(mp); tm, ne = truth(tag, f); pan = panel(img_of(tag, f), [], tm, ne, [], [f'{tag} f{f}', 'S4 REJECTED (yellow):', why[:44]])
    up = cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [cc + np.array([364, 0]) for cc in cs]; cv2.drawContours(pan, cs, -1, (0, 255, 255), 2)
    cv2.imwrite(f'{od}/S4rej_{tag}_{f:06d}.jpg', pan)
print('S4 detections', len(det), 'rejections', len(rej), '->', od)
