"""t65/probe65.py SET TAG A B DIR OUT [IDS=all|held]: item-4 probe picture: per frame original | region before (magenta) | labels (cyan =
removed background, yellow = unknown, magenta = moving px, white = closed colour core, green = added closed zone) | region after.
Velocity = rotation-compensated centroid shift vs the same id 1-2 frames earlier (pf61c.reldisp). Prints one summary line per frame."""
import sys, os, glob, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common61b as C, numpy as np, cv2
sys.path.insert(0, f'{C.N}/t61e'); import pf61e as PF
import bg65 as BG
st, tag, a, b, dd, out = sys.argv[1:7]; a, b = int(a), int(b); ids = sys.argv[7] if len(sys.argv) > 7 else 'all'
clip = C.clip_of(st, tag); P = PF.P
R = {}
for fn in sorted(glob.glob(f'{dd}/{tag}_*.pkl')):
    c = pickle.load(open(fn, 'rb'))
    for f, v in c['frames'].items():
        if a - 3 <= f <= b: R[f] = {oi: C.up(p) for oi, p in v}
cache = {}; rows = []; ZOOM = os.environ.get('ZOOM', '1') == '1'
def ol(im, m, col):
    im = im.copy(); cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, col, 1); return im
for f in range(a, b + 1):
    im = clip.img(f); tiles = [im]
    for oi, m in R.get(f, {}).items():
        if ids == 'held' and oi < 100000: continue
        v = np.zeros(2)
        for L in (1, 2):
            if f - L in R and oi in R[f - L]:
                q = P.reldisp(clip, f - L, R[f - L][oi], f, m, cache)
                if q is not None: v = q[0] / L; break
        excl = np.zeros_like(m)
        for o2, m2 in R[f].items():
            if o2 != oi: excl |= m2
        r = BG.check(clip, f, m, v, excl=excl, info_maps=True)
        lab = im.copy()
        if 'maps' in r:
            M_ = r['maps']; y0, y1, x0, x1 = M_['box']; sub = lab[y0:y1, x0:x1]
            for key, col in (('UNK', (0, 255, 255)), ('MOV', (255, 0, 255)), ('core', (255, 255, 255)), ('rem', (255, 255, 0)), ('add', (0, 255, 0))):
                sub[M_[key] & (m[y0:y1, x0:x1] | (key == 'add'))] = col
        tiles += [ol(im, m, (255, 0, 255)), lab, ol(im, r['keep'], (255, 0, 255))]
        if ZOOM:
            ys, xs = np.nonzero(m | r['keep']); cy, cx = int(ys.mean()), int(xs.mean()); hz = 28
            yA, xA = min(max(cy - hz, 0), C.H - 2 * hz), min(max(cx - hz, 0), C.W - 2 * hz)
            tiles = [cv2.resize(t[yA:yA + 2 * hz, xA:xA + 2 * hz], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for t in tiles]
            tiles[0] = ol(cv2.resize(im[yA:yA + 2 * hz, xA:xA + 2 * hz], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), np.zeros((6 * hz, 6 * hz), bool), (0, 0, 0))
            cv2.putText(tiles[0], f'f{f}', (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        print(f, oi, f"v=({v[0]:.1f},{v[1]:.1f}) area {m.sum()}->{r['keep'].sum()}", {k: r.get(k) for k in ('why', 'zstat', 'lags', 'nbg', 'nmov', 'nunk', 'namb', 'unkframe', 'ncore', 'nzrem', 'nsrem', 'nadd', 'lead', 'trail', 'tau')})
        break
    if len(tiles) == 1: continue
    rows.append(np.hstack(tiles))
img = np.vstack(rows); s = min(1.0, 1800 / img.shape[0])
cv2.imwrite(out, cv2.resize(img, None, fx=s * 1.0, fy=s * 1.0, interpolation=cv2.INTER_AREA)); print('saved', out, img.shape, 'ms/call', round(1000 * BG.STATS['t'] / max(BG.STATS['calls'], 1), 1))
