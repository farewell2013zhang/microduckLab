"""t72/gbclass72.py OUTJSON DRAWDIR SET:LOG72:INDIR ...: classify every GB guard keep (oos72 log act gb_keep: an oos71 ws/wsb drop refused)
by the kept region (input mask of object oi at f) vs truth: 'truth' (>= 10 % of its px on truth), 'touch' (within max(16, 0.5 x truth
bbox size) half px of truth = spill kept), 'away' (false kept), 'notruth' (no truth mask in that frame). Draws a seeded sample (<= 30) of
the non-truth keeps: original | kept region (magenta) + truth (green)."""
import sys, os, glob, pickle, json, random, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t72', f'{N}/t71', f'{N}/t66', f'{N}/t59'): sys.path.insert(0, p)
import common61b as C, truth59 as TR, lk51 as LK, render44 as R4
import numpy as np, cv2
H, W = C.H, C.W; SC = 2
out, dd = sys.argv[1], sys.argv[2]; rows = []; CL = {}
def truth(st, tag, f):
    if tag not in CL: CL[tag] = (C.clip_of(st, tag), None if st == 'yard61' else TR.seg(tag))
    cl, S = CL[tag]
    if st == 'yard61':
        c = cv2.imread(f'{N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
        return cl, (None if c is None else cv2.resize((c >= 10).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0)
    return cl, LK.truth_half(S, cl.Z, f, R4)
for a in sys.argv[3:]:
    st, lg, ind = a.split(':'); FR = {}
    for l in open(lg):
        d = json.loads(l)
        if d.get('act') != 'gb_keep': continue
        tag, f, oi = d['tag'], d['f'], d['oi']
        if tag not in FR:
            FR[tag] = {}
            for fn in glob.glob(f'{ind}/{tag}_*.pkl'): FR[tag].update(pickle.load(open(fn, 'rb'))['frames'])
        m = [C.up(p) for o, p in FR[tag].get(f, []) if o == oi]
        if not m: continue
        m = m[0]; cl, tm = truth(st, tag, f)
        if tm is None or not tm.any(): k = 'notruth'
        elif (m & tm).sum() >= 0.1 * m.sum(): k = 'truth'
        else:
            ys, xs = np.nonzero(tm); r = max(16, 0.5 * max(xs.max() - xs.min(), ys.max() - ys.min()))
            dt = cv2.distanceTransform((~tm).astype(np.uint8), cv2.DIST_L2, 3); k = 'touch' if dt[m].min() <= r else 'away'
        rows.append(dict(st=st, tag=tag, f=f, oi=oi, a=int(m.sum()), on=int((m & tm).sum()) if tm is not None else None, k=k, last_mv=d.get('last_mv')))
        if k != 'truth':
            im = cv2.resize(cl.img(f), (W * SC, H * SC)); t = im.copy()
            for mm, col in ((m, (255, 0, 255)), (tm if tm is not None else np.zeros((H, W), bool), (0, 220, 0))):
                u = cv2.resize(mm.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, col, 2)
            cv2.putText(im, f'{tag} {f}', (6, 20), 0, 0.5, (255, 255, 255), 2); cv2.putText(t, f'GB kept obj {oi} ({k}), last MV {d.get("last_mv")}', (6, 20), 0, 0.5, (255, 255, 255), 2)
            rows[-1]['img'] = np.hstack([im, t])
c = collections.Counter((r['st'], r['k']) for r in rows); tot = collections.Counter(r['k'] for r in rows)
os.makedirs(dd, exist_ok=True); nt = [r for r in rows if 'img' in r]
for r in random.Random(72).sample(nt, min(30, len(nt))): cv2.imwrite(f"{dd}/{r['tag']}_{r['f']}_o{r['oi']}_{r['k']}.jpg", r['img'], [cv2.IMWRITE_JPEG_QUALITY, 82])
for r in rows: r.pop('img', None)
json.dump(dict(total=dict(tot), by_set={f'{a}/{b}': v for (a, b), v in c.items()}, rows=rows), open(out, 'w'), indent=0)
print('GB keeps', len(rows), dict(tot), {f'{a}/{b}': v for (a, b), v in c.items()})
