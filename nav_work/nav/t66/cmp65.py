"""t65/cmp65.py SET TAG A B STEP DIRA DIRB OUT [LA LB]: zoomed pair sheet per frame: original | DIRA regions | DIRB regions, crop 64x64 half px
around the regions / truth, x3; truth green outline, confirmed regions magenta, held regions (id >= 100000) cyan. 4 pairs per row."""
import sys, glob, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common61b as C, numpy as np, cv2
st, tag, a, b, step, da, db, out = sys.argv[1:9]; a, b, step = int(a), int(b), int(step)
la, lb = (sys.argv[9], sys.argv[10]) if len(sys.argv) > 10 else ('A', 'B')
import lk51 as LK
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
            if a <= f <= b: R[f] = [(oi, C.up(p)) for oi, p in v]
    return R
RA, RB = regs(da), regs(db)
def draw(im, rs, tm):
    im = im.copy()
    for oi, m in rs:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (255, 255, 0) if oi >= 100000 else (255, 0, 255), 1)
    cs, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 220, 0), 1)
    return im
tiles = []; hz = 32
for f in range(a, b + 1, step):
    im = clip.img(f); tm = truth(f)
    u = tm.copy()
    for _, m in RA.get(f, []) + RB.get(f, []): u |= m
    if not u.any(): continue
    ys, xs = np.nonzero(u); cy, cx = int(np.median(ys)), int(np.median(xs))
    y0, x0 = min(max(cy - hz, 0), C.H - 2 * hz), min(max(cx - hz, 0), C.W - 2 * hz)
    cr = lambda x: cv2.resize(x[y0:y0 + 2 * hz, x0:x0 + 2 * hz], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    t0 = cr(im); cv2.putText(t0, f'f{f}', (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    t1 = cr(draw(im, RA.get(f, []), tm)); cv2.putText(t1, la, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    t2 = cr(draw(im, RB.get(f, []), tm)); cv2.putText(t2, lb, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(np.hstack([t0, t1, t2, np.full((6 * hz, 4, 3), 255, np.uint8)]))
if not tiles: print('no frames'); sys.exit()
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
img = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
s = min(1.0, 1900 / img.shape[0], 1900 / img.shape[1])
cv2.imwrite(out, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)); print('saved', out, len(tiles), 'tiles')
