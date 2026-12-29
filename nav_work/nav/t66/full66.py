"""t66/full66.py SET TAG FRAMES DIRA DIRB OUT [LA LB] [IDS]: full-frame sheet (scorer tool, truth drawn): per frame original | DIRA | DIRB at
half px x2 (or x1 when > 6 frames); truth green, confirmed regions magenta, held (id >= 100000) cyan, env MARK=file of extra masks (npz,
key f<frame>) drawn yellow (e.g. regions an own-shadow / light test removed). FRAMES = a,b,c or a-b:step."""
import sys, os, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, numpy as np, cv2
import lk51 as LK
st, tag, frs, da, db, out = sys.argv[1:7]
la, lb = (sys.argv[7], sys.argv[8]) if len(sys.argv) > 8 else ('A', 'B')
if '-' in frs:
    ab, stp = (frs.split(':') + ['1'])[:2]; a, b = map(int, ab.split('-')); FR = list(range(a, b + 1, int(stp)))
else: FR = [int(x) for x in frs.split(',')]
clip = C.clip_of(st, tag)
if st == 'yard61':
    sys.path.insert(0, f'{C.N}/t60'); from draw60 import half
    truth = lambda f: half(cv2.imread(f'{C.N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED) >= 10)
elif st == 'dP':
    for p in (f'{C.N}/t58', f'{C.N}/t53/e51', f'{C.N}/seg44'): sys.path.insert(0, p)
    import truth58 as TR; TR.patch(C.M); S = TR.seg(tag); truth = lambda f: LK.truth_half(S, clip.Z, f, C.R4)
else:
    sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR; TR.patch(C.M); S = TR.seg(tag)
    truth = lambda f: LK.truth_half(S, clip.Z, f, C.R4)
def regs(d):
    R = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            if f in FR: R[f] = [(oi, C.up(p)) for oi, p in v]
    return R
RA, RB = regs(da), regs(db)
MK = np.load(os.environ['MARK']) if os.environ.get('MARK') else None
def draw(im, rs, tm, f):
    im = im.copy()
    for oi, m in rs:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (255, 255, 0) if oi >= 100000 else (255, 0, 255), 1)
    cs, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 220, 0), 1)
    if MK is not None and f'f{f}' in MK:
        cs, _ = cv2.findContours(MK[f'f{f}'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
    return im
z = 2 if len(FR) <= 6 else 1; rows = []
for f in FR:
    if f < 0 or f >= clip.n: continue
    im = clip.img(f); tm = truth(f); t = []
    for lab_, rs in (('f%d' % f, None), (la, RA.get(f, [])), (lb, RB.get(f, []))):
        x = im.copy() if rs is None else draw(im, rs, tm, f)
        x = cv2.resize(x, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST); cv2.putText(x, lab_, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        t += [x, np.full((x.shape[0], 3, 3), 255, np.uint8)]
    rows += [np.hstack(t), np.full((3, sum(q.shape[1] for q in t), 3), 255, np.uint8)]
if not rows: print('no frames'); sys.exit()
img = np.vstack(rows); s = min(1.0, 1900 / img.shape[0], 1900 / img.shape[1])
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
cv2.imwrite(out, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)); print('saved', out, len(rows) // 2, 'frames')
