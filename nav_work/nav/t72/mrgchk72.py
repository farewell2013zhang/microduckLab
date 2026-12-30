"""t72/mrgchk72.py NSIM (= t71/mrgdraw71.py on the T72 final recorder pkls out/final_T72/mrg_*.pkl; output t72/draw/mrg, t72/res/mrg_check72.json). Original: draw T70 MRG splits: original | before (held mask) | after, the removed part
red, added part cyan, truth green. All twin + yard splits, a seeded sample of NSIM sim splits stratified by domain, plus every split in the
target clips. Unique (tag, g, before). Output draw/mrg/<set>/<tag>_<g>.jpg + res/mrg_sample.json (removed px on truth, on truth dilated 17)."""
import sys, os, pickle, json, random, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t71'); sys.path.insert(0, f'{N}/t66'); import common61b as C
sys.path.insert(0, f'{N}/t59'); import sc59
import truth59 as TR
import numpy as np, cv2
import lk51 as LK, render44 as R4
H, W = C.H, C.W; K17 = np.ones((17, 17), np.uint8); SC = 2; NS = int(sys.argv[1])
TG = {('t59c_l_s282', 3520, 3536), ('t59d_l_s283', 4849, 4856), ('vs59rea_boxes_tile_cardboard_s320', 5, 9), ('vs59hld_cylinder_tile_pulsing_s303', 162, 163)}
DOM = {}
for ln in open(f'{N}/t59/logs/simlist.txt'):
    p = ln.split()
    for t in p[2:]: DOM[t] = p[0]
sel = []
for st in ('fresh59', 'sim', 'yard61'):
    import glob as _g
    R = [r for fn in sorted(_g.glob(f'{N}/t72/out/final_T72/mrg_{st}*.pkl')) for r in pickle.load(open(fn, 'rb'))]; seen = set(); U = []
    for r in R:
        k = (r['tag'], r['g'], r['before'].tobytes())
        if r['rem'] and k not in seen: seen.add(k); U.append(r)
    intg = [r for r in U if any(r['tag'] == t and a <= r['g'] <= b for t, a, b in TG)]
    if st == 'sim':
        by = collections.defaultdict(list)
        for r in U: by[DOM.get(r['tag'], '?')].append(r)
        rng = random.Random(72); pick = []; ks = sorted(by)
        per = max(1, NS // max(len(ks), 1))
        for k in ks: pick += rng.sample(by[k], min(per, len(by[k])))
        U = pick
    print(st, 'unique splits', len(seen), 'drawn', len(U), 'in target clips', len(intg))
    sel += [(st, r, 'sample') for r in U] + [(st, r, 'target') for r in intg if r not in U]
rows = []; cache = {}
for st, r, why in sel:
    tag, g = r['tag'], r['g']
    if tag not in cache:
        cl = C.clip_of(st, tag)
        cache[tag] = (cl, None if st == 'yard61' else TR.seg(tag))
    cl, S = cache[tag]
    if st == 'yard61':
        c = cv2.imread(f'{N}/t61/truth/{tag}/{g:06d}.png', cv2.IMREAD_UNCHANGED)
        tm = np.zeros((H, W), bool) if c is None else cv2.resize((c >= 10).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    else: tm = LK.truth_half(S, cl.Z, g, R4)
    b = C.up(r['before']); a = C.up(r['after']); rm = b & ~a; ad = a & ~b; td = cv2.dilate(tm.astype(np.uint8), K17) > 0
    q = dict(st=st, dom=DOM.get(tag, st), tag=tag, g=g, why=why, before=int(b.sum()), rem=int(rm.sum()), rem_t=int((rm & tm).sum()),
             rem_d=round(float((rm & td).sum() / max(rm.sum(), 1)), 3), keep_t=int((a & tm).sum()), truth=int(tm.sum()))
    rows.append(q)
    im = cv2.resize(cl.img(g), (W * SC, H * SC)); tiles = [im.copy()]
    def ov(t, m, col):
        u = cv2.resize(m.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
        t[u > 0] = (t[u > 0] * 0.5 + np.array(col) * 0.5).astype(np.uint8)
        cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, col, 2)
    t1 = im.copy(); ov(t1, b, (255, 0, 255)); t2 = im.copy(); ov(t2, a, (255, 0, 255)); ov(t2, rm, (0, 0, 255)); ov(t2, ad, (255, 255, 0))
    ut = cv2.resize(tm.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(ut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for t in (tiles[0], t1, t2): cv2.drawContours(t, cs, -1, (0, 220, 0), 2)
    cv2.putText(tiles[0], f'{tag[-14:]} g{g}', (6, 20), 0, 0.5, (255, 255, 255), 2); cv2.putText(t1, 'T72 before MRG split', (6, 20), 0, 0.5, (255, 255, 255), 2)
    cv2.putText(t2, 'after (red = removed)', (6, 20), 0, 0.5, (255, 255, 255), 2)
    out = np.hstack([tiles[0], t1, t2]); bar = np.zeros((24, out.shape[1], 3), np.uint8)
    cv2.putText(bar, f"rem {q['rem']} px, on truth {q['rem_t']}, near truth {q['rem_d']}; kept on truth {q['keep_t']} of {q['truth']} ({why})", (6, 17), 0, 0.45, (255, 255, 255), 1)
    od = f'{N}/t72/draw/mrg/{st}'; os.makedirs(od, exist_ok=True); fn = f'{od}/{tag}_{g}'
    while os.path.exists(fn + '.jpg'): fn += 'b'
    cv2.imwrite(fn + '.jpg', np.vstack([out, bar]), [cv2.IMWRITE_JPEG_QUALITY, 82]); q['jpg'] = fn + '.jpg'
json.dump(rows, open(f'{N}/t72/res/mrg_check72.json', 'w'), indent=0)
print('drawn', len(rows), 'removed px on truth > 0:', sum(r['rem_t'] > 0 for r in rows), 'removed px', sum(r['rem'] for r in rows), 'on truth', sum(r['rem_t'] for r in rows), 'mostly on truth (>50 %)', sum(r['rem_t'] > 0.5 * r['rem'] for r in rows))
