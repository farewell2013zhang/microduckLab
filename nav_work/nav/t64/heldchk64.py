"""t64/heldchk64.py KIND SET DIR TAG [TAG ...] (SCORER only, uses truth): every HELD region (combo id >= 100000) of DIR on every chunk frame:
held regions, held on target (>= 30 % within truth + 8 px, or >= 75 px), held WRONG (< 10 % within truth + 16 px and, yard, not on a neutral
plant), held hit of a moving target. KIND t59 (twin fresh / vision-sim), twin (probe dP), yard (TD dir with truth/). Prints one JSON line;
env WL=file writes the wrong (tag, frame, id) list."""
import sys, os, glob, pickle, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
kind, st, dd, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path.insert(0, f'{N}/t64'); import common61b as C
import numpy as np, cv2
if kind == 't59':
    sys.path.insert(0, f'{N}/t59'); import sc59, truth59 as TR
elif kind == 'twin':
    for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44'): sys.path.insert(0, p)
    import truth58 as TR
if kind != 'yard': TR.patch(C.M)
import lk51 as LK
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def dil(m, k): return cv2.dilate(m.astype(np.uint8), k) > 0
TD = os.environ.get('TD', f'{N}/t61')
tot = dict(held=0, on=0, wrong=0, hitmov=0, frames_wrong=0); WL = []
for tag in tags:
    clip = C.clip_of(st, tag)
    if kind != 'yard': S = TR.seg(tag)
    for fn in sorted(glob.glob(f'{dd}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            hv = [(oi, C.up(p)) for oi, p in v if oi >= 100000]
            if not hv: continue
            if kind == 'yard':
                cl = cv2.imread(f'{TD}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
                if cl is None: continue
                from_half = lambda m: cv2.resize(m.astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
                tmh = from_half(cl >= 10); neu = from_half((cl >= 1) & (cl <= 3)); mov = tmh.sum() >= 10
            else:
                tmh = LK.truth_half(S, clip.Z, f, C.R4); neu = np.zeros_like(tmh); mov = clip.Z['npx'][f] >= 40 and float(clip.Z['tspeed'][f]) > 0.1
            d8, d16 = dil(tmh, K9), dil(tmh, K17); fw = False
            for oi, m in hv:
                a = m.sum(); tot['held'] += 1
                if (m & d8).sum() >= 0.3 * a or (m & d8).sum() >= 75:
                    tot['on'] += 1; tot['hitmov'] += int(mov)
                elif (m & d16).sum() < 0.1 * a and not ((m & dil(neu, K9)).sum() >= 0.5 * a):
                    tot['wrong'] += 1; fw = True; WL.append((tag, int(f), int(oi)))
            tot['frames_wrong'] += fw
if os.environ.get('WL'): json.dump(WL, open(os.environ['WL'], 'w'))
print(json.dumps(dict(dir=dd, **tot)))
