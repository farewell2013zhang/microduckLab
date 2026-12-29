"""t25/b25.py [--draw]: T25 Part B (analysis only): where the c3r (Be7f, h2 c3) losses of the MOVING target sit, and what false-blob
locks look like, on the 12 tuning recs (existing c3r replay: t19/out rows, t19/truth frames + truth19, t25/res/cls_c3r (err25), t22/res/net_Be7f,
t19/cache_real masks + light).
Lost moving = err classes missed / sparse / notlocked (target visible, speed > 0.1 m/s, not on target). Denominator = visible moving frames.
Per frame: dist (m), area = visible target px (npx_v, full 360x640), raw image speed |d centroid| px/frame (incl. ego motion), own image speed
f*v/(15*d) px/frame (object motion only, upper bound), turn = true camera rotation deg/frame (max of this and previous frame),
border = truth bbox touches the image border, contrast = Lab distance between the truth mask mean and a 4..14 px ring around it.
False-blob-born wrong locks: per lock id born off the target: birth path (net@/mem@/switch@/coast@), turn at birth, birth-blob mean net
light, near target (birth point within 40 px of the truth bbox), blob touching the border; frames = its wrong-lock frames.
Writes res/b25.txt (+ res/b25_feat.npz), --draw: draw/partB/ examples (original | result)."""
import sys, os, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth'); sys.path.insert(0, f'{N}/t7q')
from load import load
from truth19 import truth_v19
from common import K
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
FX = float(K[0, 0]); W_, H_ = 360, 640; CD = f'{N}/t19/cache_real'; OUT = f'{N}/t25/res'
MOV = ('missed', 'sparse', 'notlocked')


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rb.T @ Ra) - 1) / 2, -1, 1))))


def cache_frames(tag, need):
    out = {}
    if not need: return out
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); n = int(z['n'])
        for j in range(n):
            i = int(z[f'i_{j}'])
            if i in need:
                sh = tuple(z[f'shape_{j}']); m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)
                lt = np.zeros(sh, np.float32); lt[m] = z[f'lv_{j}'].astype(np.float32) / 255.0; out[i] = (m, lt)
    return out


def features():
    feat = {k: [] for k in ('tag', 'i', 'cls', 'vis', 'mov', 'dist', 'area', 'rawv', 'ownv', 'turn', 'border', 'contr', 'wcls', 'trk')}
    locks = []
    K4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); K14 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    for tag in TAGS:
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}
        fz = np.load(f'{N}/t19/truth/frames_{tag}_rp_c3r_v19.npz'); trk, vis, on = fz['trk'], fz['vis'], fz['on']; n = len(trk)
        C = np.load(f'{OUT}/cls_c3r_{tag}.npz'); CL, CW = C['L'], C['W']
        rows = [json.loads(l) for l in open(f'{N}/t19/out/{tag}.trk_rp_c3r.jsonl')][:n]
        Rt = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rt_cv']
        F = load(tag, f'{N}/t9/runs')['F']
        sp = Z['speed'][:n]; d = Z['dist'][:n]
        r1 = np.zeros(n); r1[1:] = [rot_deg(Rt[i], Rt[i - 1]) for i in range(1, n)]
        turn = np.maximum(r1, np.r_[0, r1[:-1]])
        cu, cv_ = Z['cu_v'][:n], Z['cv_v'][:n]
        rawv = np.full(n, np.nan); rawv[1:] = np.hypot(np.diff(cu), np.diff(cv_))
        ownv = FX * sp / (15.0 * np.maximum(d, 0.05))
        border = (Z['x0'][:n] <= 1) | (Z['y0'][:n] <= 1) | (Z['x1'][:n] >= W_ - 2) | (Z['y1'][:n] >= H_ - 2)
        mov = vis & (sp > 0.1)
        contr = np.full(n, np.nan)
        for i in np.nonzero(mov)[0]:
            bgr = cv2.imread(F['path'][i]); tm = truth_v19(bgr, Z, i)[0].astype(np.uint8)
            if tm.sum() < 20: continue
            ring = (cv2.dilate(tm, K14) > 0) & ~(cv2.dilate(tm, K4) > 0)
            if ring.sum() < 20: continue
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[..., 0] *= 100 / 255.0; lab[..., 1:] -= 128
            contr[i] = float(np.linalg.norm(lab[tm > 0].mean(0) - lab[ring].mean(0)))
        for k, v in (('tag', [tag] * n), ('i', np.arange(n)), ('cls', CL), ('vis', vis), ('mov', mov), ('dist', d), ('area', Z['npx_v'][:n]),
                     ('rawv', rawv), ('ownv', ownv), ('turn', turn), ('border', border), ('contr', contr), ('wcls', CW), ('trk', trk)):
            feat[k].append(np.asarray(v))
        # false-blob-born locks
        born = {}
        for i, r in enumerate(rows):
            if trk[i] and r['id'] not in born: born[r['id']] = i
        fb = {lid: i0 for lid, i0 in born.items() if not on[i0]}
        netidx = np.array([r['i'] for r in rows if r['net']])
        need = {int(netidx[np.searchsorted(netidx, i0, 'right') - 1]) for i0 in fb.values() if np.searchsorted(netidx, i0, 'right') > 0}
        cf = cache_frames(tag, need)
        wf = {}
        for i in range(n):
            if CW[i] == 'falseblob': wf[rows[i]['id']] = wf.get(rows[i]['id'], 0) + 1
        for lid, i0 in fb.items():
            r = rows[i0]; u, v = r['u'], r['v']
            if u is None: continue
            p = r['path'].split('@')[0]
            k = np.searchsorted(netidx, i0, 'right') - 1; light = np.nan; btouch = False
            if k >= 0 and int(netidx[k]) in cf:
                m, lt = cf[int(netidx[k])]
                nl, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
                uu, vv = int(min(max(u, 0), W_ - 1)), int(min(max(v, 0), H_ - 1)); lb = lab[vv, uu]
                if lb == 0:
                    ys, xs = np.nonzero(lab > 0)
                    if len(xs):
                        j = np.argmin((xs - uu) ** 2 + (ys - vv) ** 2)
                        if (xs[j] - uu) ** 2 + (ys[j] - vv) ** 2 <= 400: lb = lab[ys[j], xs[j]]
                if lb > 0:
                    bm = lab == lb; light = float(lt[bm].mean()); ys, xs = np.nonzero(bm)
                    btouch = bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W_ - 2 or ys.max() >= H_ - 2)
            inv = Z['inview'][i0] > 0 and np.isfinite(Z['x0'][i0])
            near = bool(inv and (Z['x0'][i0] - 40 <= u <= Z['x1'][i0] + 40) and (Z['y0'][i0] - 40 <= v <= Z['y1'][i0] + 40))
            locks.append(dict(tag=tag, i=i0, id=lid, path=p, turn=float(turn[i0]), light=light, near=near, border=btouch, frames=wf.get(lid, 0)))
        print(tag, 'done', flush=True)
    feat = {k: np.concatenate(v) for k, v in feat.items()}
    np.savez(f'{OUT}/b25_feat.npz', **feat); json.dump(locks, open(f'{OUT}/b25_locks.json', 'w'))
    return feat, locks


BINS = {'dist': ([0, 1, 2, 3, 5, 99], 'm'), 'area': ([0, 100, 400, 1600, 6400, 1e9], 'px'), 'rawv': ([0, 1, 3, 10, 30, 1e9], 'px/fr'),
        'ownv': ([0, 0.5, 1, 2, 5, 1e9], 'px/fr'), 'turn': ([0, 0.5, 1, 2, 4, 1e9], 'deg/fr'), 'contr': ([0, 10, 20, 40, 1e9], 'dLab')}


def table(f, P):
    mv = f['mov']; L = np.isin(f['cls'], MOV)
    P(f"visible moving frames {mv.sum()}, lost moving (missed/sparse/notlocked) {int((mv & L).sum())}: "
      + ' '.join(f"{c} {int((mv & (f['cls'] == c)).sum())}" for c in MOV))
    for key, (edges, unit) in list(BINS.items()) + [('border', ([0, 0.5, 1.5], 'cut'))]:
        x = f[key].astype(float); P(f"\n== {key} ({unit}): bin  n_vis_moving  lost% (missed / sparse / notlocked frames)")
        for a, b in zip(edges[:-1], edges[1:]):
            s = mv & (x >= a) & (x < b); ns = int(s.sum())
            if ns == 0: continue
            P(f"  [{a:g},{b:g})  {ns:6d}  {100 * (s & L).sum() / ns:5.1f}%  " + ' / '.join(str(int((s & (f['cls'] == c)).sum())) for c in MOV))
        s = mv & ~np.isfinite(x)
        if s.sum(): P(f"  nan  {int(s.sum())}  {100 * (s & L).sum() / s.sum():.1f}%")


def excess(f, region, ref, cls=MOV):
    """lost frames in region above what the ref loss rate would give (frames recoverable if region reached the ref rate)."""
    mv = f['mov']; L = np.isin(f['cls'], cls)
    r = mv & region; rr = mv & ref
    rate = (rr & L).sum() / max(rr.sum(), 1)
    return int((r & L).sum()), int(r.sum()), rate, max(0.0, (r & L).sum() - rate * r.sum())


def main():
    if os.path.exists(f'{OUT}/b25_feat.npz') and '--redo' not in sys.argv:
        f = dict(np.load(f'{OUT}/b25_feat.npz', allow_pickle=True)); locks = json.load(open(f'{OUT}/b25_locks.json'))
    else:
        f, locks = features()
    o = open(f'{OUT}/b25.txt', 'w')
    P = lambda s: (o.write(s + '\n'))
    table(f, P)
    nan0 = lambda k: np.nan_to_num(f[k].astype(float), nan=-1)
    d, a, ov, rv, t, b, c = nan0('dist'), nan0('area'), nan0('ownv'), nan0('rawv'), nan0('turn'), f['border'].astype(bool), nan0('contr')
    P('\n== candidate directions: lost-moving frames in the region, visible-moving frames, ref loss rate, EXCESS (recoverable if the region reached the ref rate)')
    D = {
        'longer baseline (own image speed < 1 px/fr, ref >= 2)': (((ov < 1) & (ov >= 0)), ((ov >= 2))),
        'longer baseline, far (dist >= 3 m & own < 2 px/fr, ref dist < 3 & own >= 2)': (((d >= 3) & (ov < 2)), ((d < 3) & (ov >= 2))),
        'resolution / crop (area < 400 px, ref 1600..6400)': (((a < 400) & (a >= 0)), ((a >= 1600) & (a < 6400))),
        'resolution / crop (area < 1600 px, ref 1600..6400)': (((a < 1600) & (a >= 0)), ((a >= 1600) & (a < 6400))),
        'ego/turn robustness (turn >= 2 deg/fr, ref < 1)': ((t >= 2), (t < 1)),
        'border cut (ref not cut)': ((b), (~b)),
        'low contrast (dLab < 20, ref >= 40)': (((c < 20) & (c >= 0)), (c >= 40)),
        'fast image motion (raw >= 30 px/fr, ref 3..30)': ((rv >= 30), ((rv >= 3) & (rv < 30))),
    }
    for k in D:
        reg, ref = D[k]
        for cl, nm in ((MOV, 'all3'), (('missed', 'sparse'), 'recall')):
            nl, nr, rate, ex = excess(f, reg, ref, cl)
            P(f"  {k:78s} {nm:6s} lost {nl:5d} of {nr:5d} ({100 * nl / max(nr, 1):4.1f}%), ref {100 * rate:4.1f}%, excess {ex:6.0f}")
    # overlap of the main regions among lost-moving frames
    mv = f['mov']; L = np.isin(f['cls'], MOV) & mv
    R = {'slow_own<1': (ov < 1) & (ov >= 0), 'far>=3': d >= 3, 'small<400': (a < 400) & (a >= 0), 'turn>=2': t >= 2, 'border': b, 'lowc<20': (c < 20) & (c >= 0)}
    P('\n== lost-moving frames per region and overlaps (rows x cols, frames)')
    P('  ' + ' '.join(f'{k:>11s}' for k in R))
    for k1, r1 in R.items():
        P(f'{k1:>11s} ' + ' '.join(f'{int((L & r1 & r2).sum()):11d}' for r2 in R.values()))
    none = L.copy()
    for r in R.values(): none &= ~r
    P(f'  lost-moving in none of these regions: {int(none.sum())} of {int(L.sum())}')
    # false-blob locks
    P('\n== false-blob-born wrong locks (c3r): frames = falseblob wrong-lock frames of locks born off the target')
    tot = sum(l['frames'] for l in locks); P(f"  locks {len(locks)}, frames {tot} (err class falseblob {int((f['wcls'] == 'falseblob').sum())})")
    trk = f['trk'].astype(bool); tt = f['turn'].astype(float)
    P('  by turn at birth (deg/fr): bin  locks  frames  tracked-frames-in-bin  births per 1000 frames in bin')
    for lo, hi in zip(BINS['turn'][0][:-1], BINS['turn'][0][1:]):
        ls = [l for l in locks if lo <= l['turn'] < hi]; nf = int(((tt >= lo) & (tt < hi)).sum())
        P(f"   [{lo:g},{hi:g})  {len(ls):4d}  {sum(l['frames'] for l in ls):6d}  {nf:6d}  {1000 * len(ls) / max(nf, 1):.2f}")
    W = f['wcls'] == 'falseblob'
    P('  falseblob wrong-lock frames by CURRENT turn: ' + '  '.join(f"[{lo:g},{hi:g}) {int((W & (tt >= lo) & (tt < hi)).sum())} ({100 * (W & (tt >= lo) & (tt < hi)).sum() / max((trk & (tt >= lo) & (tt < hi)).sum(), 1):.1f}% of tracked)" for lo, hi in zip(BINS['turn'][0][:-1], BINS['turn'][0][1:])))
    for key, fn in (('birth path', lambda l: l['path']), ('near target (<=40 px of bbox)', lambda l: 'near' if l['near'] else 'far'),
                    ('birth-blob net light', lambda l: 'nan' if not np.isfinite(l['light']) else ('light>=0.5' if l['light'] >= 0.5 else 'light<0.5')),
                    ('blob touches border', lambda l: 'border' if l['border'] else 'inside')):
        g = {}
        for l in locks: g.setdefault(fn(l), []).append(l['frames'])
        P(f"  by {key}: " + '  '.join(f"{k} {len(v)} locks / {sum(v)} fr" for k, v in sorted(g.items(), key=lambda x: -sum(x[1]))))
    # ego excess: births above the slow-turn birth rate
    slow = [l for l in locks if l['turn'] < 1]; nslow = int((tt < 1).sum()); rs = len(slow) / max(nslow, 1)
    fast = [l for l in locks if l['turn'] >= 2]; nfast = int((tt >= 2).sum())
    mfr = np.mean([l['frames'] for l in fast]) if fast else 0
    P(f"  ego excess: births at turn >= 2: {len(fast)} in {nfast} frames vs slow rate {1000 * rs:.2f}/1000 -> excess births {len(fast) - rs * nfast:.1f} x mean {mfr:.0f} fr = {(len(fast) - rs * nfast) * mfr:.0f} wrong frames")
    mid = [l for l in locks if 1 <= l['turn'] < 2]; nmid = int(((tt >= 1) & (tt < 2)).sum()); mm = np.mean([l['frames'] for l in mid]) if mid else 0
    P(f"  ego excess 1..2 deg/fr: births {len(mid)} in {nmid} frames -> excess {len(mid) - rs * nmid:.1f} x mean {mm:.0f} fr = {(len(mid) - rs * nmid) * mm:.0f} wrong frames")
    o.close(); print(open(f'{OUT}/b25.txt').read()[-6000:])
    if '--draw' in sys.argv: draw(f, locks)


def draw(f, locks):
    dd = f'{N}/t25/draw/partB'; os.makedirs(dd, exist_ok=True)
    nan0 = lambda k: np.nan_to_num(f[k].astype(float), nan=-1)
    mv = f['mov'].astype(bool); L = np.isin(f['cls'], MOV) & mv
    T = {'slow_own': L & (nan0('ownv') < 1) & (nan0('ownv') >= 0), 'small_area': L & (nan0('area') < 400) & (nan0('area') >= 0),
         'far': L & (nan0('dist') >= 3), 'fast_turn': L & (nan0('turn') >= 2), 'border_cut': L & f['border'].astype(bool),
         'low_contrast': L & (nan0('contr') < 20) & (nan0('contr') >= 0)}
    tags = f['tag']; ii = f['i'].astype(int)
    for name, s in T.items():
        best = (0, None, None)
        for tag in TAGS:
            m = s[tags == tag]; idx = ii[tags == tag]; j = 0
            while j < len(m):
                if m[j]:
                    k = j
                    while k < len(m) and m[k]: k += 1
                    if k - j > best[0]: best = (k - j, tag, int(idx[(j + k) // 2]))
                    j = k
                else: j += 1
        if best[1] is None: continue
        _one(dd, name, best[1], best[2], best[0], f)
    lk = max(locks, key=lambda l: l['frames'] if l['turn'] >= 2 else 0)
    _one(dd, 'falseblob_fastturn_birth', lk['tag'], lk['i'], lk['frames'], f)


def _one(dd, name, tag, i, n, f):
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, f'{N}/t9/runs')['F']
    rows = [json.loads(l) for l in open(f'{N}/t19/out/{tag}.trk_rp_c3r.jsonl')]
    netidx = [r['i'] for r in rows if r['net']]; ni = max(x for x in netidx if x <= i)
    cf = cache_frames(tag, {ni})
    bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Z, i)[0]
    if ni in cf: nm = cf[ni][0]; res[nm] = (0.5 * res[nm] + [127, 0, 127]).astype(np.uint8)
    res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
    k = rows[i]
    if k.get('bb'): cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (0, 0, 255), 2)
    if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, (0, 0, 255), -1)
    sel = (f['tag'] == tag) & (f['i'].astype(int) == i); g = lambda key: float(f[key][sel][0]) if sel.any() else float('nan')
    cv2.putText(res, f"c3r {name} f{i} {k['st']} {f['cls'][sel][0] if sel.any() else ''}", (4, 18), 0, 0.45, (255, 255, 255), 1)
    cv2.putText(res, f"d{g('dist'):.1f}m A{g('area'):.0f} own{g('ownv'):.2f} raw{g('rawv'):.1f} turn{g('turn'):.1f} dLab{g('contr'):.0f}", (4, 36), 0, 0.4, (255, 255, 255), 1)
    im = cv2.resize(np.hstack([bgr, res]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    p = f'{dd}/{name}_{tag}_f{i}_n{n}.jpg'; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)


main()
