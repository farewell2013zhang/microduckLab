"""t74/draw73.py SET DBG.pkl OUTDIR [tag:g0-g1 ...]: region graph drawings of rco73 records:
crop original | before (T72 MRG-off mask, red) | after (T73, green) | regions: static blue, moving red, unknown grey (inside the object
bright, outside dim), removed hatched black, added yellow; boundaries: interior-class yellow, outer-class white. Header = verdict per lag."""
import sys, os, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C
import numpy as np, cv2
st, dbg, out = sys.argv[1], sys.argv[2], sys.argv[3]; sel = sys.argv[4:]
os.makedirs(out, exist_ok=True)
def want(d):
    if not sel: return True
    for s in sel:
        t, rg = s.split(':'); a, b = map(int, rg.split('-'))
        if d['tag'] == t and a <= d['g'] <= b: return True
    return False
D = pickle.load(open(dbg, 'rb')); clips = {}; nd = 0
import glob
T72D = os.environ.get('T72D'); T72C = {}
TRC = {}
def truthm(tag, g):
    try:
        if st == 'yard61':
            c = cv2.imread(f'{C.N}/t61/truth/{tag}/{g:06d}.png', cv2.IMREAD_UNCHANGED)
            return None if c is None else cv2.resize((c >= 10).astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
        sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR, lk51 as LK
        if tag not in TRC: TRC[tag] = TR.seg(tag)
        return LK.truth_half(TRC[tag], clips[tag].Z, g, C.R4)
    except Exception: return None
def t72mask(tag, g):
    # union of all T72 output regions in frame g (T72 = MRG split on), None if no T72D
    if not T72D: return None
    if tag not in T72C:
        FR = {}
        for fn in sorted(glob.glob(f'{T72D}/{tag}_*.pkl')): FR.update(pickle.load(open(fn, 'rb'))['frames'])
        T72C[tag] = FR
    m = np.zeros((C.H, C.W), bool)
    for _, p in T72C[tag].get(g, []): m |= C.up(p)
    return m
for d in D:
    if not want(d): continue
    if d['tag'] not in clips: clips[d['tag']] = C.clip_of(st, d['tag'])
    clip = clips[d['tag']]; y0, y1, x0, x1 = d['box']; img = clip.img(d['g'])[y0:y1, x0:x1].copy(); hh, ww = img.shape[:2]
    lab = d['lab'].astype(np.int32)
    if lab.shape != (hh, ww): lab = cv2.resize(lab, (ww, hh), interpolation=cv2.INTER_NEAREST)
    bm = C.up(d['before'])[y0:y1, x0:x1]; am = C.up(d['after'])[y0:y1, x0:x1]
    S = 4 if max(hh, ww) < 90 else 3 if max(hh, ww) < 140 else 2
    def big(x): return cv2.resize(x, (ww * S, hh * S), interpolation=cv2.INTER_NEAREST)
    def ov(m, col):
        z = img.copy(); z[m] = (0.45 * z[m] + 0.55 * np.array(col)).astype(np.uint8); z = big(z)
        cs, _ = cv2.findContours(big(m.astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(z, cs, -1, col, 1); return z
    rg = np.zeros((hh, ww, 3), np.uint8)
    cols = dict(S=(255, 120, 0), M=(0, 0, 255), U=(150, 150, 150))
    for r, v in enumerate(d['verd']):
        c = np.array(cols[v], float) * (1.0 if d['inside'][r] else 0.45); rg[lab == r] = c.astype(np.uint8)
        if r in d['rem']: rg[(lab == r) & ((np.add.outer(np.arange(hh), np.arange(ww)) % 4) == 0)] = 0
        if r in d['add']: rg[lab == r] = (0, 255, 255)
    rgb = big(rg)
    for key, c in d.get('mcls', {}).items():
        i, j = map(int, key.split(','))
        e = ((lab == i) & (cv2.dilate((lab == j).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
        rgb[big(e.astype(np.uint8)) > 0] = (0, 230, 230) if c == 'int' else (255, 255, 255) if c == 'out' else (90, 90, 90)
    for r in range(len(d['verd'])):
        ys, xs = np.nonzero(lab == r)
        if len(xs) >= 30: cv2.putText(rgb, str(r), (int(xs.mean() * S), int(ys.mean() * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    t7 = t72mask(d['tag'], d['g']); tm = truthm(d['tag'], d['g']); im0 = big(img)
    if tm is not None:
        cs, _ = cv2.findContours(big(tm[y0:y1, x0:x1].astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im0, cs, -1, (0, 230, 0), 1)
    row = np.hstack([im0, ov(bm, (0, 0, 255))] + ([ov(t7[y0:y1, x0:x1], (255, 0, 255))] if t7 is not None else []) + [ov(am, (0, 200, 0)), rgb])
    inf = d['info']
    hdr = np.zeros((40, row.shape[1], 3), np.uint8)
    cv2.putText(hdr, f"{d['tag']} g{d['g']} obj{d['obj']} rem {inf.get('nrem', 0)} add {inf.get('nadd', 0)} mova {inf.get('mova')} {inf.get('why', '')}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(hdr, f"law {inf.get('law')}  | orig (truth green) | before (T72) | [T72 magenta, all regions] | after T74 | regions S blue M red U grey; edges BY MOTION: interior yellow / outer white / unknown dark grey", (4, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    cv2.imwrite(f"{out}/{d['tag']}_g{d['g']}_o{d['obj']}.jpg", np.vstack([hdr, row])); nd += 1
print('drawn', nd)
