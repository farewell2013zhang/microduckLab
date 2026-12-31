"""t74/oc74.py (env BASED = base output dir, TAGV = variant name) FINALDIR NPER: outline check of T73 vs T72. For every rco73 change record in FINALDIR/dbg_*.pkl (T73 after mask of one
object), the T72 mask near it (T72 union of output regions within 9 px of before|after) is compared with the T73 mask: added = T73 & ~T72,
removed = T72near & ~(all T73 regions of the frame) (>= 20 px counts). Judged against truth (dilated 2 px): add right if >= 70 % of added px on truth, wrong if
<= 30 %, else mixed; remove right if <= 30 % of removed px on truth, wrong if >= 70 %, else mixed. Counts over ALL changes, plus a seeded
sample of NPER per (dataset stratum, add/remove), drawn original (truth green) | T72 (magenta) | T73 (green; added cyan, removed red)
into draw/outline/<stratum>/. Output res/outline_check73.json."""
import sys, os, glob, pickle, json, random, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); import common61b as C
sys.path.insert(0, f'{N}/t59'); import sc59
import truth59 as TR
import numpy as np, cv2
TV = os.environ.get('TAGV', 'T74')
import lk51 as LK, render44 as R4
H, W = C.H, C.W; FD, NPER = sys.argv[1], int(sys.argv[2]); SC = 2
K5 = np.ones((5, 5), np.uint8); K19 = np.ones((19, 19), np.uint8)
DOM = {}
for ln in open(f'{N}/t59/logs/simlist.txt'):
    p = ln.split()
    for t in p[2:]: DOM[t] = p[0]
SETOF = dict(fresh59='fresh59', sim1='sim', sim2='sim', dP='dP', yard61='yard61')
T72 = {}; CL = {}; SG = {}
def t72(st, tag, root=os.environ.get('BASED', f'{N}/t72/out/final_T72')):
    if (root, st, tag) not in T72:
        FR = {}
        for fn in sorted(glob.glob(f'{root}/{st}/{tag}_*.pkl')): FR.update(pickle.load(open(fn, 'rb'))['frames'])
        T72[(root, st, tag)] = FR
    return T72[(root, st, tag)]
def truth(st, tag, g):
    try:
        if st == 'yard61':
            c = cv2.imread(f'{N}/t61/truth/{tag}/{g:06d}.png', cv2.IMREAD_UNCHANGED)
            return None if c is None else cv2.resize((c >= 10).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if tag not in CL: CL[tag] = C.clip_of(st, tag); SG[tag] = TR.seg(tag)
        return LK.truth_half(SG[tag], CL[tag].Z, g, R4)
    except Exception: return None
def judge(px, on, kind):
    if px < 20: return None
    fr = on / px
    if kind == 'add': return 'right' if fr >= 0.7 else 'wrong' if fr <= 0.3 else 'mixed'
    return 'right' if fr <= 0.3 else 'wrong' if fr >= 0.7 else 'mixed'
rows = []
for fn in sorted(glob.glob(f'{FD}/dbg_*.pkl')):
    key = os.path.basename(fn)[4:-4]; st = SETOF[key]
    for d in pickle.load(open(fn, 'rb')):
        if not (d['info'].get('nrem') or d['info'].get('nadd')): continue
        tag, g = d['tag'], d['g']; b = C.up(d['before']); a = C.up(d['after'])
        near = cv2.dilate((a | b).astype(np.uint8), K19) > 0
        u = np.zeros((H, W), bool)
        for _, p in t72(st, tag).get(g, []): u |= C.up(p)
        a73 = np.zeros((H, W), bool)
        for _, p in t72(st, tag, FD).get(g, []): a73 |= C.up(p)   # all T73 regions of the frame (a removal = T72 px no T73 region keeps)
        n72 = u & near; ad = a & ~u; rm = n72 & ~a73 & near
        tm = truth(st, tag, g)
        if tm is None: continue
        td = cv2.dilate(tm.astype(np.uint8), K5) > 0
        strat = 'twin' if st in ('fresh59', 'dP') else 'yard' if st == 'yard61' else 'sim_' + DOM.get(tag, '?')
        q = dict(st=st, strat=strat, tag=tag, g=g, obj=d['obj'], add=int(ad.sum()), add_on=int((ad & td).sum()), rem=int(rm.sum()),
                 rem_on=int((rm & td).sum()), truth=int(tm.sum()))
        q['ja'] = judge(q['add'], q['add_on'], 'add'); q['jr'] = judge(q['rem'], q['rem_on'], 'rem')
        if q['ja'] is None and q['jr'] is None: continue
        q['_m'] = [np.packbits(x.ravel()) for x in (u, a, ad, rm, tm)]; rows.append(q)
def cnt(rs, k): return dict(collections.Counter(r[k] for r in rs if r[k] is not None))
allc = dict(n=len(rows), add=cnt(rows, 'ja'), rem=cnt(rows, 'jr'))
bys = collections.defaultdict(lambda: dict(add=[], rem=[]))
for r in rows:
    if r['ja']: bys[r['strat']]['add'].append(r)
    if r['jr']: bys[r['strat']]['rem'].append(r)
rng = random.Random(74); pick = []; seen = set()
for s in sorted(bys):
    for k in ('add', 'rem'):
        c = [r for r in bys[s][k] if (r['tag'], r['g']) not in seen]
        for r in rng.sample(c, min(NPER, len(c))): seen.add((r['tag'], r['g'])); pick.append((k, r))
out = []
for k, r in pick:
    st, tag, g = r['st'], r['tag'], r['g']; u, a, ad, rm, tm = [np.unpackbits(x)[:H * W].reshape(H, W) > 0 for x in r['_m']]
    if st == 'yard61':
        im = cv2.resize(cv2.imread(f'{N}/t61/root/t53/runs/{tag}_frames/{g:06d}.jpg'), (W, H), interpolation=cv2.INTER_AREA)
    else: im = CL[tag].img(g)
    im = cv2.resize(im, (W * SC, H * SC))
    def ov(t, m, col, fill=0.5):
        z = cv2.resize(m.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
        t[z > 0] = (t[z > 0] * (1 - fill) + np.array(col) * fill).astype(np.uint8)
        cs, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, col, 2)
    t0 = im.copy(); t1 = im.copy(); ov(t1, u, (255, 0, 255)); t2 = im.copy(); ov(t2, a, (0, 200, 0)); ov(t2, ad, (255, 255, 0), 0.7); ov(t2, rm, (0, 0, 255), 0.7)
    zt = cv2.resize(tm.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(zt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for t in (t0, t1, t2): cv2.drawContours(t, cs, -1, (0, 230, 0), 1)
    cv2.putText(t0, f'{tag[-22:]} g{g}', (6, 20), 0, 0.5, (255, 255, 255), 2); cv2.putText(t1, 'T72', (6, 20), 0, 0.5, (255, 255, 255), 2)
    cv2.putText(t2, TV + ' (cyan added)', (6, 20), 0, 0.5, (255, 255, 255), 2)
    row = np.hstack([t0, t1, t2]); bar = np.zeros((24, row.shape[1], 3), np.uint8)
    cv2.putText(bar, f"[{k}] add {r['add']} px on truth {r['add_on']} -> {r['ja']}; rem {r['rem']} on truth {r['rem_on']} -> {r['jr']}", (6, 17), 0, 0.45, (255, 255, 255), 1)
    od = f'{N}/t74/draw/outline_{TV}/{r["strat"]}'; os.makedirs(od, exist_ok=True); fn = f'{od}/{tag}_{g}'
    while os.path.exists(fn + '.jpg'): fn += 'b'
    cv2.imwrite(fn + '.jpg', np.vstack([row, bar]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    o = {kk: v for kk, v in r.items() if kk != '_m'}; o['kind'] = k; o['jpg'] = fn + '.jpg'; out.append(o)
samp = dict(n=len(out), add=cnt([o for o in out if o['kind'] == 'add'], 'ja'), rem=cnt([o for o in out if o['kind'] == 'rem'], 'jr'),
            by_strat={s: dict(add=cnt([o for o in out if o['kind'] == 'add' and o['strat'] == s], 'ja'),
                              rem=cnt([o for o in out if o['kind'] == 'rem' and o['strat'] == s], 'jr')) for s in sorted(bys)})
json.dump(dict(all=allc, sample=samp, rows=out), open(f'{N}/t74/res/outline_check_{TV}.json', 'w'), indent=0)
print('ALL', json.dumps(allc)); print('SAMPLE', json.dumps(samp))
