"""t75/pc74.py FINALDIR NDRAW: proposal check. Every output region of a prop74 object (base id % 100000 in [ID0, ID0 + 10000), detector or
held) in FINALDIR (fresh59, sim, yard61) is classified per frame against truth: ON truth if >= 50 % of its px lie on truth dilated 2 px;
SPILL if not on truth but within the scorer's near zone (max(16, 0.5 x truth bbox) half px) of truth; FALSE otherwise (also when the frame has
no mover truth). Counts per set and per variant -> res/prop_check_<TAGV>.json; a seeded sample of NDRAW per class drawn
original (truth green) | T72 (magenta) | variant (proposal object yellow, other regions magenta) into draw/prop_<TAGV>/<class>/."""
import sys, os, glob, pickle, json, random, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); import common61b as C
sys.path.insert(0, f'{N}/t59'); import truth59 as TR
import lk51 as LK, render44 as R4
import numpy as np, cv2
H, W = C.H, C.W; FD, ND = sys.argv[1], int(sys.argv[2]); TV = os.environ.get('TAGV', 'T75'); ID0 = 60000; SC = 2
B72 = f'{N}/t72/out/final_T72'
CL = {}; SG = {}
def truth(st, tag, g):
    try:
        if st == 'yard61':
            c = cv2.imread(f'{N}/t61/truth/{tag}/{g:06d}.png', cv2.IMREAD_UNCHANGED)
            return None if c is None else cv2.resize((c >= 10).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if tag not in CL: CL[tag] = C.clip_of(st, tag); SG[tag] = TR.seg(tag)
        return LK.truth_half(SG[tag], CL[tag].Z, g, R4)
    except Exception: return None
def frames(root, st, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{root}/{st}/{tag}_*.pkl')): FR.update(pickle.load(open(fn, 'rb'))['frames'])
    return FR
rows = []; cnt = collections.defaultdict(collections.Counter)
for st in ('fresh59', 'sim', 'yard61'):
    tags = sorted({os.path.basename(f).rsplit('_', 2)[0] for f in glob.glob(f'{FD}/{st}/*.pkl')})
    for tag in tags:
        FR = frames(FD, st, tag)
        for g, v in FR.items():
            for oi, p in v:
                if not (ID0 <= oi % 100000 < ID0 + 10000): continue
                m = C.up(p); a = int(m.sum())
                if a == 0: continue
                t = truth(st, tag, g)
                if t is None or not t.any(): cls = 'false'; on = 0
                else:
                    on = int((m & (cv2.dilate(t.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).sum())
                    ys, xs = np.nonzero(t); r = max(16, int(0.5 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
                    near = cv2.dilate(t.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
                    cls = 'on' if on >= 0.5 * a else 'spill' if (m & near).any() else 'false'
                held = oi >= 100000
                cnt[st][cls] += 1; cnt[st][cls + ('_held' if held else '_det')] += 1
                kind = ''
                if cls == 'false':
                    ys, xs = np.nonzero(m)
                    bt = ys.min() <= 2 or xs.min() <= 2 or ys.max() >= H - 3 or xs.max() >= W - 3
                    below = False
                    if t is not None and t.any():
                        ty, tx = np.nonzero(t); xo = min(xs.max(), tx.max()) - max(xs.min(), tx.min()) + 1
                        below = xo >= 0.3 * (xs.max() - xs.min() + 1) and ys.mean() > ty.max() - 0.2 * (ty.max() - ty.min() + 1)
                    kind = ('yard_ground' if st == 'yard61' else 'below_mover(refl/shadow)' if below else 'border(stripes/edge)' if bt
                            else 'large_near_static' if a >= 1500 else 'other')
                    cnt[st]['false:' + kind] += 1
                rows.append((st, tag, int(g), int(oi), a, on, cls, kind))
rng = random.Random(75); od = f'{N}/t75/draw/prop_{TV}'; nd = 0
KINDS = sorted({r[7] for r in rows if r[7]})
for cls in ['on', 'spill'] + ['false:' + k for k in KINDS]:
    c = [r for r in rows if r[6] == cls] if ':' not in cls else [r for r in rows if r[6] == 'false' and r[7] == cls.split(':')[1]]
    for st, tag, g, oi, a, on, _, kind in rng.sample(c, min(ND, len(c))):
        cl = C.clip_of(st, tag); img = cl.img(g); t = truth(st, tag, g)
        def panel(title, regs):
            x = cv2.resize(img, (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
            for m_, col in regs:
                cs, _ = cv2.findContours(cv2.resize(m_.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(x, cs, -1, col, 2)
            cv2.putText(x, title, (6, 20), 0, 0.5, (255, 255, 255), 2); return x
        tr = [(t, (0, 255, 0))] if t is not None else []
        b72 = [(C.up(p), (255, 0, 255)) for _, p in frames(B72, st, tag).get(g, [])]
        vv = [(C.up(p), (0, 255, 255) if o == oi else (255, 0, 255)) for o, p in frames(FD, st, tag).get(g, [])]
        im = np.hstack([panel('original + truth (green)', tr), panel('T72 (magenta)', b72), panel(f'{TV}: proposal obj yellow', vv)])
        bar = np.zeros((26, im.shape[1], 3), np.uint8); cv2.putText(bar, f'{tag} g{g} obj {oi} area {a} on-truth px {on} class {cls}', (6, 18), 0, 0.5, (255, 255, 255), 1)
        cd_ = cls.replace(':', '_').replace('(', '_').replace(')', '').replace('/', '_'); os.makedirs(f'{od}/{cd_}', exist_ok=True); cv2.imwrite(f'{od}/{cd_}/{tag}_{g}_{oi}.jpg', np.vstack([bar, im])); nd += 1
json.dump(dict(counts={k: dict(v) for k, v in cnt.items()}, rows=rows), open(f'{N}/t75/res/prop_check_{TV}.json', 'w'))
print(TV, {k: dict(v) for k, v in cnt.items()}, 'drawn', nd)
