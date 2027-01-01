"""t80/draw80b.py (det80b: + hint overlays in col 3) SET TAG DBGPKL OUTDIR [CHUNKDIR]: stage-1 drawings of the region layer, per-region laws and groups for the frames in a
det80 debug pickle. Panel per frame: original | regions (colour boundaries) | laws (grey static, red moving translation, magenta moving
scale, orange moving rotation, blue unknown, black not tested) | objects of CHUNKDIR output (yellow outline; held = cyan) with truth
(green outline, vision-sim / twin truth59). Legend under each panel. 3x zoom."""
import sys, os, pickle, glob
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t66', f'{N}/t59'):
    if p not in sys.path: sys.path.insert(0, p)
import common61b as C
import numpy as np, cv2
import truth59 as TR, lk51 as LK, render44 as R4
H, W = C.H, C.W; Z = 3
st, tag, dbp, od = sys.argv[1:5]; cd = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(od, exist_ok=True)
clip = C.clip_of(st, tag)
try: S = TR.seg(tag)
except Exception: S = None
DB = pickle.load(open(dbp, 'rb'))
OUT = {}
if cd:
    for fn in glob.glob(f'{cd}/{tag}_*.pkl'):
        A = pickle.load(open(fn, 'rb'))
        for f, v in A['frames'].items(): OUT[f] = [(i, C.up(p)) for i, p in v]


def bnd(lab):
    b = np.zeros(lab.shape, bool); b[:, 1:] |= lab[:, 1:] != lab[:, :-1]; b[1:] |= lab[1:] != lab[:-1]; return b


def cont(img, m, col, t=1):
    m2 = cv2.resize(m.astype(np.uint8), (W * Z, H * Z), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, t)


def legend(img, items):
    bar = np.full((18 * len(items) + 6, img.shape[1], 3), 255, np.uint8)
    for i, (t, c) in enumerate(items):
        cv2.rectangle(bar, (4, 4 + 18 * i), (16, 16 + 18 * i), c, -1); cv2.putText(bar, t, (22, 15 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return np.concatenate([img, bar], 0)


for g in sorted(DB):
    d = DB[g]; im = clip.img(g); lab = d['lab']; big = lambda x: cv2.resize(x, (W * Z, H * Z), interpolation=cv2.INTER_NEAREST)
    tm = LK.truth_half(S, clip.Z, g, R4) if S is not None else np.zeros((H, W), bool)
    p0 = big(im.copy())
    p1 = im.copy(); p1[bnd(lab)] = (0, 0, 255)
    hn = d.get('hints') or {}
    def pairb(pairs):
        mm = np.zeros((H, W), bool)
        for i, j in pairs:
            a = lab == i; b_ = lab == j; k3 = np.ones((3, 3), np.uint8)
            mm |= (a & (cv2.dilate(b_.astype(np.uint8), k3) > 0)) | (b_ & (cv2.dilate(a.astype(np.uint8), k3) > 0))
        return mm
    p1[pairb(hn.get('outer', []))] = (255, 0, 0); p1[pairb(hn.get('join', []))] = (0, 255, 0) if False else (255, 0, 255)
    p1[pairb(hn.get('cb', []))] = (0, 165, 255)
    p1 = big(p1)
    for c in hn.get('cuts', []):
        cv2.circle(p1, (c['x'] * Z, c['yn'] * Z), 5, (0, 165, 255), 2); cv2.circle(p1, (c['x'] * Z, c['yf'] * Z), 5, (0, 90, 160), 2)
    l0 = d.get('lab0'); p1b = im.copy()
    if l0 is not None: p1b[bnd(l0)] = (255, 0, 255)
    p1b = big(p1b)
    col = np.zeros((H, W, 3), np.uint8)
    for r, L in d['LAW'].items():
        v = L[0]; m = lab == r
        if v == 's': c = (150, 150, 150)
        elif v == 'm': c = (0, 0, 255)
        else: c = (255, 120, 40)
        col[m] = c
    p2 = big((0.45 * im + 0.55 * col).astype(np.uint8)); b2 = big(bnd(lab).astype(np.uint8)) > 0; p2[b2] = (0, 0, 0)
    for rs, v, mode in d['objs']:
        m = np.isin(lab, rs); cont(p2, m, (0, 255, 255), 2)
        ys, xs = np.nonzero(m); cv2.putText(p2, f'{mode[0]} {v[0]:.1f},{v[1]:.1f}', (int(xs.min()) * Z, max(12, int(ys.min()) * Z - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    p3 = big(im.copy())
    for i, m in OUT.get(g, []): cont(p3, m, (0, 255, 255) if i < 100000 else (255, 255, 0), 2)
    cont(p3, tm, (0, 255, 0), 1)   # truth only in the output column (user 2027-01-01: column 1 clean)
    p0 = legend(p0, [('col 1: original frame, no overlay', (255, 255, 255))])
    p1b = legend(p1b, [('col 2: raw single-frame reg75 region boundaries', (255, 0, 255))])
    p1 = legend(p1, [('col 3: refined regions (edge snap, propagated, cut, motion split)', (0, 0, 255)), ('hint a: contact-step cut boundary (circles near/far contact)', (0, 165, 255)),
                     ('hint b: floating-face join edge', (255, 0, 255)), ('hint c: outer boundary (straight + step + T-junction)', (255, 0, 0))])
    p2 = legend(p2, [('col 4: per-region law fill:', (255, 255, 255)), ('static', (150, 150, 150)), ('moving', (0, 0, 255)), ('unknown', (255, 120, 40)), ('not tested (huge)', (0, 0, 0)), ('frame group outline (law t/s/r, v px/frame)', (0, 255, 255))])
    p3 = legend(p3, [('col 5: final output after persistence:', (255, 255, 255)), ('T80 output', (0, 255, 255)), ('T80 held', (255, 255, 0)), ('truth mover', (0, 255, 0))])
    hh = max(p.shape[0] for p in (p0, p1b, p1, p2, p3))
    pad = lambda p: np.concatenate([p, np.full((hh - p.shape[0], p.shape[1], 3), 255, np.uint8)], 0)
    out = np.concatenate([pad(p) for p in (p0, p1b, p1, p2, p3)], 1)
    cv2.putText(out, f'{tag} f{g}', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.imwrite(f'{od}/{tag}_{g:05d}.png', out)
print('drew', len(DB))
