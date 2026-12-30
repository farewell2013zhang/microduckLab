"""t67/crops.py SET TAG FRAMES(a-b:step) OUT [OD1 [OD2]]: full-res crops around the truth animal (k=0) with truth outline (green) and outputs
of OD1 (magenta) / OD2 (cyan) outlines; tiles 2x zoom, label frame. Downscaled sheet."""
import sys, os, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, numpy as np, cv2
st, tag, fs, out = sys.argv[1:5]; ODs = sys.argv[5:]; N = C.N; clip = C.clip_of(st, tag)
a, b, s = [int(x) for x in fs.replace('-', ':').split(':')]
TD = os.environ.get('TD', f'{N}/t61'); K = int(os.environ.get('K', '0')); R = int(os.environ.get('R', '40'))
FRs = []
for od in ODs:
    F = {}
    for fn in sorted(glob.glob(f'{od}/{tag}_*.pkl')):
        A = pickle.load(open(fn, 'rb'))
        for f, v in A['frames'].items(): F[f] = [C.up(p) for _, p in v]
    FRs.append(F)
tiles = []; lc = None
for f in range(a, b + 1, s):
    im = cv2.imread(f'{C.M.RUNS}/{tag}_frames/{f:06d}.jpg'); Hf, Wf = im.shape[:2]
    cl = cv2.imread(f'{TD}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
    tm = cv2.resize(((cl == 10 + K)).astype(np.uint8), (Wf, Hf), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(tm)
    if len(xs): lc = (int(xs.mean()), int(ys.mean()))
    if lc is None: continue
    cx, cy = lc; x0, y0 = max(0, min(Wf - 2 * R, cx - R)), max(0, min(Hf - 2 * R, cy - R))
    cr = im[y0:y0 + 2 * R, x0:x0 + 2 * R].copy()
    big = cv2.resize(cr, (4 * R, 4 * R), interpolation=cv2.INTER_NEAREST)
    def outl(m, col):
        mm = cv2.resize(m.astype(np.uint8), (Wf, Hf), interpolation=cv2.INTER_NEAREST)[y0:y0 + 2 * R, x0:x0 + 2 * R]
        mm = cv2.resize(mm, (4 * R, 4 * R), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(big, cs, -1, col, 1)
    outl(tm, (0, 255, 0))
    for F, col in zip(FRs, ((255, 0, 255), (255, 255, 0))):
        for m in F.get(f, []): outl(m, col)
    cv2.putText(big, str(f), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    tiles.append(big)
nc = 8; rows = []
while tiles:
    r = tiles[:nc]; tiles = tiles[nc:]
    r += [np.zeros_like(r[0])] * (nc - len(r)); rows.append(np.hstack(r))
sh = np.vstack(rows); sc = min(1.0, 1400 / sh.shape[1]); sh = cv2.resize(sh, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
os.makedirs(os.path.dirname(out) or '.', exist_ok=True); cv2.imwrite(out, sh, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(out, sh.shape)
