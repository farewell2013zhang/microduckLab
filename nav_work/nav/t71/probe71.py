"""t71/probe71.py SET TAG F0 F1 STEP [INDIR]: per detector region bg66 per-pixel maps (BG green / MOV red / UNK yellow, removed px hatched
blue) with (a) v = track velocity (bg66 lags) and (b) forced lags -8/-4/+4/+8. Drawn to t71/draw/probe/<tag>_<f>.jpg."""
import sys, os, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t70'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C
sys.path.insert(0, f'{C.N}/t61e'); import pf61e as PF
import bg66 as BG
import numpy as np, cv2
PC = PF.P; BG.BP['SHO'] = 1
H, W = C.H, C.W
st, tag, f0, f1, step = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
IN = sys.argv[6] if len(sys.argv) > 6 else f'{C.N}/t61e/out/final/{st}/main1/C12_S3+S4'
clip = C.clip_of(st, tag)
FR = {}
for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
    A = pickle.load(open(fn, 'rb'))
    if A['b'] < f0 - 20 or A['a'] > f1 + 20: continue
    for f, v in A['frames'].items(): FR[f] = [(oi, C.up(p)) for oi, p in v]
trk = {}
for f, v in FR.items():
    for oi, m in v: trk.setdefault(oi, {})[f] = m
def vel_of(tr, f):
    for L in (1, 2, -1, -2):
        h = f - L
        if h in tr:
            q = PC.reldisp(clip, h, tr[h], f, tr[f], {}) if L > 0 else PC.reldisp(clip, f, tr[f], h, tr[h], {})
            if q is not None: return q[0] / abs(L)
    return np.zeros(2)
SC = 2; od = f'{C.N}/t71/draw/probe'; os.makedirs(od, exist_ok=True)
def draw(img, m, r, title):
    t = cv2.resize(img, (W * SC, H * SC))
    if 'maps' in r:
        mp = r['maps']; y0, y1, x0, x1 = mp['box']
        for k, c in (('BG', (0, 200, 0)), ('MOV', (0, 0, 255)), ('UNK', (0, 220, 255))):
            z = np.zeros((H, W), bool); z[y0:y1, x0:x1] = mp[k] & m[y0:y1, x0:x1]
            u = cv2.resize(z.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST) > 0
            t[u] = (t[u] * 0.4 + np.array(c) * 0.6).astype(np.uint8)
    u = cv2.resize(m.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, (255, 0, 255), 2)
    k = cv2.resize(r['keep'].astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, (255, 255, 255), 2)
    for i, s in enumerate(title): cv2.putText(t, s, (4, 16 + 16 * i), 0, 0.42, (255, 255, 255), 1)
    return t
for f in range(f0, f1 + 1, step):
    img = clip.img(f); tiles = [cv2.resize(img, (W * SC, H * SC))]
    allm = FR.get(f, [])
    for j, (oi, m) in enumerate(allm):
        ex = np.zeros((H, W), bool)
        for jj, (_, mm) in enumerate(allm):
            if jj != j: ex |= mm
        v = vel_of(trk[oi], f)
        ra = BG.check(clip, f, m, v, excl=ex, info_maps=True)
        nb = [(-1, f - 8), (-1, f - 4), (1, f + 4), (1, f + 8)]
        rb = BG.check(clip, f, m, np.zeros(2), excl=ex, info_maps=True, nbforce=nb)
        for nm, r in (('v', ra), ('L4/8', rb)):
            ln = [f'o{oi} {nm} v=({v[0]:.1f},{v[1]:.1f}) a={int(m.sum())} {r.get("why")} lags {r.get("lags")}',
                  f'bg {r.get("nbg")} mov {r.get("nmov")} unk {r.get("nunk")} amb {r.get("namb")} keep {int(r["keep"].sum())}', f'{r.get("zstat")} core {r.get("ncore")} zrem {r.get("nzrem")} srem {r.get("nsrem")}']
            tiles.append(draw(img, m, r, ln)); print(f, *ln)
    out = np.hstack(tiles[:7]); cv2.imwrite(f'{od}/{tag}_{f}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 85])
