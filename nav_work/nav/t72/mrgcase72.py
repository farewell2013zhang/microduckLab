"""t72/mrgcase72.py: C evidence for the user's MRG cases. Per case (tag, g): row 1 = original + truth | detector input (t61e) | det71b (oos71)
| T71b final (held ids >= 100000 magenta, detector cyan); row 2 = T71b held mask BEFORE the MRG split (removed red) | tex69 colour zones
inside the mask (removed zones red, zones moving at lag 4 blue, others grey; label nmov/nbg) | colour-edge map (Lab gradient) of the crop
| T72 final (env T72F, if given). Writes draw/C/<tag>_<g>.jpg and prints the per-zone evidence."""
import sys, os, pickle, glob
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t72', f'{N}/t71', f'{N}/t66', f'{N}/t59'): sys.path.insert(0, p)
import common61b as C, truth59 as TR, lk51 as LK, render44 as R4
import numpy as np, cv2
H, W = C.H, C.W; SC = 2
CASES = [('vs59seq_walker_on_wood_s300', 144), ('vs59hld_camo_wood_s304', 67), ('vs59rea_boxes_tile_cardboard_s310', 163), ('vs59phg_s9106', 115), ('vs59phg_s9100', 40)]
if len(sys.argv) > 1: CASES = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[1:]]
REC = pickle.load(open(f'{N}/t72/out/mrg/mrg_sim.pkl', 'rb'))
def frame(d, tag, g):
    for fn in glob.glob(f'{d}/{tag}_*.pkl'):
        A = pickle.load(open(fn, 'rb'))
        if g in A['frames']: return A['frames'][g]
    return []
def ov(t, m, col, a=0.45):
    u = cv2.resize(m.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
    t[u > 0] = (t[u > 0] * (1 - a) + np.array(col) * a).astype(np.uint8)
    cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, col, 1)
def objs(t, v, label):
    for oi, p in v: ov(t, C.up(p), (255, 0, 255) if oi >= 100000 else (255, 255, 0))
    cv2.putText(t, label, (6, 20), 0, 0.5, (255, 255, 255), 2)
os.makedirs(f'{N}/t72/draw/C', exist_ok=True)
for tag, g in CASES:
    cl = C.clip_of('sim', tag); tm = LK.truth_half(TR.seg(tag), cl.Z, g, R4)
    ev = [r for r in REC if r['tag'] == tag and r['g'] == g and r['rem']]
    im = cv2.resize(cl.img(g), (W * SC, H * SC)); ut = cv2.resize(tm.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
    tcs, _ = cv2.findContours(ut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    t0 = im.copy(); cv2.putText(t0, f'{tag[-22:]} g{g}', (6, 20), 0, 0.5, (255, 255, 255), 2)
    t1 = im.copy(); objs(t1, frame(f'{N}/t61e/out/final/sim/main1/C12_S3+S4', tag, g), 'detector input (t61e)')
    t2 = im.copy(); objs(t2, frame(f'{N}/t71/out/det71b/sim/main1/C12_S3+S4', tag, g), 'det71b (oos71)')
    v3 = frame(f'{N}/t71/out/final_T71b/sim', tag, g); t3 = im.copy(); objs(t3, v3, 'T71b final (magenta held)')
    print(tag, g, 'T71b final ids', [(oi, int(C.up(p).sum()), int((C.up(p) & tm).sum())) for oi, p in v3], 'truth', int(tm.sum()), 'events', len(ev))
    row2 = []
    if ev:
        r = ev[0]; b = C.up(r['before']); a = C.up(r['after']); rm = b & ~a
        t4 = im.copy(); ov(t4, b, (255, 0, 255)); ov(t4, rm, (0, 0, 255), 0.6)
        cv2.putText(t4, f'T71b before MRG split, red removed {int(rm.sum())} (truth {int((rm & tm).sum())})', (6, 20), 0, 0.42, (255, 255, 255), 1)
        y0, y1, x0, x1 = r['box']; lab = r['lab']; zs = r['zones']; t5 = im.copy()
        rng = np.random.RandomState(0)
        for i, (ins, tot, nm, nb) in zs.items():
            z = np.zeros((H, W), bool); z[y0:y1, x0:x1] = lab == i; z &= b
            gone = (z & rm).sum() >= 0.5 * z.sum(); mv = nm is not None and nm >= 0.3
            ov(t5, z, (0, 0, 255) if gone else (255, 80, 0) if mv else tuple(int(c) for c in rng.randint(90, 200, 3)), 0.55)
            ys, xs = np.nonzero(z)
            if len(xs): cv2.putText(t5, f'{nm}/{nb}', (int(xs.mean() * SC) - 20, int(ys.mean() * SC)), 0, 0.33, (255, 255, 255), 1)
            print('  zone', i, 'in', ins, 'tot', tot, 'nmov', nm, 'nbg', nb, 'removed' if gone else '', 'truth px', int((z & tm).sum()))
        cv2.putText(t5, 'tex69 zones: red removed, blue moving (nmov/nbg lag 4)', (6, 20), 0, 0.42, (255, 255, 255), 1)
        L = cv2.cvtColor(cl.img(g), cv2.COLOR_BGR2LAB).astype(np.float32)
        gm = np.zeros((H, W), np.float32)
        for c in range(3): gm += cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1) ** 2
        gm = np.sqrt(gm); gm = np.clip(gm / max(np.percentile(gm, 99), 1) * 255, 0, 255).astype(np.uint8)
        t6 = cv2.cvtColor(cv2.resize(gm, (W * SC, H * SC)), cv2.COLOR_GRAY2BGR); ov(t6, rm, (0, 0, 255), 0.3)
        cv2.putText(t6, 'Lab colour-edge strength (red = cut part)', (6, 20), 0, 0.42, (255, 255, 255), 1)
        row2 = [t4, t5, t6]
    if os.environ.get('T72F'):
        t7 = im.copy(); objs(t7, frame(os.environ['T72F'], tag, g), 'T72 final'); row2.append(t7)
    while len(row2) < 4: row2.append(np.zeros_like(im))
    rows = [t0, t1, t2, t3] + row2
    for t in rows: cv2.drawContours(t, tcs, -1, (0, 220, 0), 1)
    out = np.vstack([np.hstack(rows[:4]), np.hstack(rows[4:])])
    cv2.imwrite(f'{N}/t72/draw/C/{tag}_{g}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 82])
