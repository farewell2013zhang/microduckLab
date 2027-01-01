"""t79/draw79.py (= t71/draw71.py + a colour legend bar: region id -> colour per panel, truth = green) LIST OUTROOT: draw original | T70 | T71 for every line 'SET TAG F NOTE...' of LIST (SET fresh59 | sim | yard61).
Regions in their own colour + output id, truth green. Output OUTROOT/<SET>/<tag>_<f>.jpg (never overwrites: adds _b, _c ...).
Optional env COLS='T70=dir,T71=dir' per set root (default t70/out/final_T70/<SET>, t71/out/final_T71/<SET>)."""
import sys, os, glob, pickle, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t59'); import sc59
import truth59 as TR
import numpy as np, cv2
import ref46 as M, lk51 as LK, render44 as R4
sys.path.insert(0, f'{N}/t66'); import common61b as C
LIST, OR = sys.argv[1], sys.argv[2]
DEF = [('T70', f'{N}/t70/out/final_T70'), ('T71', f'{N}/t71/out/final_T71')]
COLS = [tuple(e.split('=')) for e in os.environ['COLS'].split(',')] if os.environ.get('COLS') else DEF
PAL = [(255, 0, 255), (0, 165, 255), (255, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (128, 0, 255), (0, 128, 128)]
PALN = ['magenta', 'orange', 'cyan', 'red', 'blue', 'yellow', 'pink', 'olive']
YR = f'{N}/t61/root'; YT = f'{N}/t61/truth'
jobs = collections.defaultdict(list)
for ln in open(LIST):
    p = ln.split()
    if len(p) >= 3: jobs[(p[0], p[1])].append((int(p[2]), ' '.join(p[3:])))
def load(d, tag, fs):
    FR = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            if f in fs: FR[f] = v
    return FR
for (st, tag), items in jobs.items():
    fs = {f for f, _ in items}; FRS = [load(r.replace('ST', st) if 'ST' in r else f'{r}/{st}', tag, fs) for _, r in COLS]
    if st == 'yard61':
        H, W = 320, 180; SC = 2
        def img(f): return cv2.resize(cv2.imread(f'{YR}/t53/runs/{tag}_frames/{f:06d}.jpg'), (W, H), interpolation=cv2.INTER_AREA)
        def tru(f):
            p = f'{YT}/{tag}/{f:06d}.png'; c = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
            return np.zeros((H, W), bool) if c is None else cv2.resize((c >= 10).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    else:
        H, W = M.H, M.W; SC = 2; clip = C.clip_of(st, tag); Z = clip.Z
        try: S = TR.seg(tag)
        except Exception: S = None
        def img(f): return clip.img(f)
        def tru(f): return LK.truth_half(S, Z, f, R4) if S is not None else np.zeros((H, W), bool)
    od = f'{OR}/{st}'; os.makedirs(od, exist_ok=True)
    for f, note in items:
        im = img(f); tm = tru(f); big = cv2.resize(im, (W * SC, H * SC)); tiles = []
        LEG = []; t0 = big.copy(); cv2.putText(t0, f'{tag[-12:]} f{f}', (6, 20), 0, 0.55, (255, 255, 255), 2); tiles.append(t0)
        ut = cv2.resize(tm.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
        for (nm, _), FR in zip(COLS, FRS):
            t = big.copy(); info = []; leg = []
            for k, (oi, p) in enumerate(FR.get(f, [])):
                m = np.unpackbits(p)[:H * W].reshape(H, W)
                c = PAL[k % len(PAL)]; u = cv2.resize(m.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
                t[u > 0] = (t[u > 0] * 0.55 + np.array(c) * 0.45).astype(np.uint8)
                cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, c, 2)
                info.append(f'{oi}:{int(m.sum())}'); leg.append(f'{oi}={PALN[k % len(PALN)]}')
            cs, _ = cv2.findContours(ut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, (0, 220, 0), 2)
            cv2.putText(t, nm, (6, 20), 0, 0.6, (255, 255, 255), 2); cv2.putText(t, ' '.join(info)[:48], (6, H * SC - 8), 0, 0.42, (255, 255, 255), 1)
            tiles.append(t); LEG.append(f"{nm}: {', '.join(leg) or 'none'}")
        out = np.hstack(tiles)
        bar = np.zeros((26, out.shape[1], 3), np.uint8); cv2.putText(bar, note[:150], (6, 18), 0, 0.5, (255, 255, 255), 1)
        bar2 = np.zeros((22, out.shape[1], 3), np.uint8); cv2.putText(bar2, ('legend: truth=green | ' + ' | '.join(LEG))[:170], (6, 15), 0, 0.42, (255, 255, 255), 1)
        out = np.vstack([out, bar, bar2]); fn = f'{od}/{tag}_{f}'; sfx = ''
        while os.path.exists(fn + sfx + '.jpg'): sfx = '_' + chr(ord(sfx[-1]) + 1 if sfx else ord('b'))
        cv2.imwrite(fn + sfx + '.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(st, tag, len(items), 'drawn')
