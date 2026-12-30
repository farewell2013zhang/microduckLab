"""t72/oos72.py SET TAG...: T72 = oos71 (T71b: WSBD=1) + object-level checks over each detector object's frames (design 055 §122). Env IN / OUT,
P72='K=V,..', LOG72 jsonl. Per chunk, pass 1 = per region exactly the oos71 decision (lib72.stat_maps2 = lib71.stat_maps maps) + the lib72
outline edge-motion verdict + own-motion measures; pass 2 per detector object in frame order:
- measured moving at f (MV): outline verdict 'moving', or >= MVPX of the both-sides-testable px clearly different on BOTH sides (with
  >= 0.5 of the region testable on both sides), or CRM 'moving' (when oos71 computed it).
- GB (item B, recent-motion guard): if the object was MV within the last GBT s (frames before f, and f itself), an oos71 ws / wsb drop is
  refused (region kept) unless the object has SLIPPED since its last MV frame s:
  * source lost: at s the object's mask covered >= SRCO of another object o' (the duplicate on the mover), o' was MV in [s, f], and at f
    o' is still there and the object keeps <= SRCF of its px within SRCD px of o';
  * appearance: tex69 region statistics of the current mask vs the mask at s, in units of the object's own frame-to-frame spread
    (cc = dist / max(KM nu, floor, 0.05) > SLC).
- VE (item A): a region is dropped when its outline is STATIC-verified (lib72 verdict static; or unknown with a static verdict and no moving
  verdict of the same object within +-VEW frames) and the guard allows it (no MV within GBT s, or slipped). Moving frames are never dropped.
Off (VE=0, GB=0) = oos71 T71b output."""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t72', f'{N}/t71', f'{N}/t66', f'{N}/t69', f'{N}/t70'): sys.path.insert(0, p)
import common61b as C
import bg66 as BG
import tex69 as TX
import t70lib as T7
import lib71 as L7, lib72 as L2
import numpy as np, cv2
BG.BP['SHO'] = 1
H, W = C.H, C.W
P = dict(WS=1, SP=1, LAGS=(8, 16), WST=0.6, WSB=0.95, WSD=0.02, WSL=8, CRMG=1, WSB1=1, AMIN=30, MSMIN=15, SPMV=0.2, SPB=0.9, SPD=0.05, SPL=16, SPK=0.3, WSBD=1, WSBT=0.6,
         VE=1, GB=1, GBT=3.0, MVPX=0.2, VEW=3, SRCO=0.5, SRCF=0.1, SRCD=4, SLC=1.5, KM=3.0, MVS=1, GBK=1)
for kv in [x for x in os.environ.get('P72', '').split(',') if x]:
    k, v = kv.split('='); P[k] = type(P[k])(eval(v)) if not isinstance(P[k], tuple) else eval(v)
for k, v in [x.split('=') for x in os.environ.get('EP72', '').split(',') if x]: L2.EP[k] = type(L2.EP[k])(eval(v))
def pack(m): return np.packbits(m.ravel())
TT = dict(ev=0.0, desc=0.0)


def process(clip, f, m, ex):
    """= oos71.process (identical decisions) + returns R"""
    a = int(m.sum())
    if a < P['AMIN']: return m, None, None
    past, fut = L7.side_lags(clip, f, P['LAGS'])
    R = L2.stat_maps2(clip, f, m, ex, past, fut)
    if R is None or not R['sides']: return m, None, None
    y0, y1, x0, x1 = R['box']; mr = R['mr']; sides = R['sides']
    fr = L7.frac(sides, mr); info = dict(fr={s: [round(float(x), 3) for x in q] for s, q in fr.items()})
    if P['WS'] and all(q[0] >= P['WST'] and q[1] >= P['WSB'] and q[2] <= P['WSD'] for q in fr.values()) and max(q[3] for q in fr.values()) >= P['WSL']:
        cr = [T7.crm(clip, f, m, d_, ex)[0] for d_ in (1, -1)] if P['CRMG'] else []
        info['crm'] = cr
        if 'moving' not in cr: info['act'] = 'ws'; return None, info, R
    wsbd_ok = not P['WSBD'] or not any(q[0] >= P['WSBT'] and q[2] > P['WSD'] for q in fr.values())
    if P['WSB1'] and wsbd_ok and len(sides) == 2 and max(q[3] for q in fr.values()) >= P['WSL']:
        t1 = sides[-1][0] | sides[1][0]; tt = t1 & mr; nt = max(int(tt.sum()), 1)
        b1 = float(((sides[-1][1] | sides[1][1]) & tt).sum() / nt); mv = float((sides[-1][2] & sides[1][2] & tt).sum() / nt)
        info['b1'] = [round(tt.sum() / max(a, 1), 3), round(b1, 3), round(mv, 3)]
        if tt.sum() >= P['WST'] * a and b1 >= P['WSB'] and mv <= P['WSD']:
            cr = info.get('crm') or [T7.crm(clip, f, m, d_, ex)[0] for d_ in (1, -1)]
            info['crm'] = cr
            if 'moving' not in cr and 'static' in cr: info['act'] = 'wsb'; return None, info, R
    if P['SP'] and len(sides) == 2:
        S = TX.segment(np.ascontiguousarray(clip.img(f)[y0:y1, x0:x1]), TX.palette(clip)); lab = S['lab']; n = S['n']
        ins = np.bincount(lab[mr], minlength=n); tot = np.bincount(lab.ravel(), minlength=n)
        bothd = sides[-1][2] & sides[1][2] & mr
        mov, sta = [], []
        for i in range(n):
            if ins[i] < P['MSMIN'] or ins[i] < 0.5 * tot[i]: continue
            sel = (lab == i) & mr; q = L7.frac(sides, sel)
            tb = sides[-1][0] & sides[1][0] & sel
            if tb.sum() >= 0.5 * sel.sum() and (bothd & sel).sum() >= P['SPMV'] * max(tb.sum(), 1): mov.append(i)
            elif all(x[0] >= 0.5 and x[1] >= P['SPB'] and x[2] <= P['SPD'] for x in q.values()) and max(x[3] for x in q.values()) >= P['SPL']: sta.append(i)
        if mov and sta:
            keep = mr & ~np.isin(lab, sta)
            n2, lb2 = cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)
            if n2 > 1:
                cnt = np.bincount(lb2[bothd & keep], minlength=n2); cnt[0] = 0
                kk = lb2 == int(np.argmax(cnt)) if cnt.max() > 0 else np.zeros_like(keep)
                if kk.sum() >= P['SPK'] * a:
                    out = np.zeros((H, W), bool); out[y0:y1, x0:x1] = kk
                    info.update(act='split', rem=int(a - kk.sum()), nmov=len(mov), nsta=len(sta)); return out, info, R
    return m, info, R


def own_measures(clip, f, m, R, info):
    """outline verdict + per-px both-sides change + tex69 descriptor of the region"""
    d = dict(a=int(m.sum()))
    if R is None: return d
    sides = R['sides']; mr = R['mr']
    if len(sides) == 2:
        tb = sides[-1][0] & sides[1][0] & mr; nt = int(tb.sum())
        d['bd'] = float((sides[-1][2] & sides[1][2] & tb).sum() / max(nt, 1)) if nt >= 0.5 * d['a'] else None
    if P['VE'] or P['GB']:
        t0 = time.time(); E = L2.edge_verify(R, f); TT['ev'] += time.time() - t0
        d['ev'] = {k: E[k] for k in ('verdict', 'mov', 'sta', 'ncand', 'ang', 'drho', 'rs')}
    t0 = time.time(); y0, y1, x0, x1 = R['box']
    ci, gi, _ = TX.features(np.ascontiguousarray(clip.img(f)[y0:y1, x0:x1]), TX.palette(clip)); F = TX.onehot(ci, gi, len(TX.palette(clip)))
    d['u'], d['n'] = TX.mask_desc(F, mr, len(TX.palette(clip))); TT['desc'] += time.time() - t0
    d['crm'] = info.get('crm') if info else None
    return d


def is_mv(d):
    v = d.get('ev', {}).get('verdict')
    if v == 'moving': return True
    # T72 r2 (MVS=1): a static-verified outline overrides the per-px / cover-reveal cues (those also fire when a NEIGHBOURING mover covers or
    # reveals the region's border, s283 4847: the cylinder passing the wall patch)
    if P['MVS'] and v == 'static': return False
    if d.get('bd') is not None and d['bd'] >= P['MVPX']: return True
    return bool(d.get('crm') and 'moving' in d['crm'])


def decide(clip, FR, M0, D, lg, tag, cnt):
    """pass 2. FR[f] = list of (oi, packed in, out71 mask or None (dropped) or 'same', info); M0[f][oi] = input mask; D[f][oi] = measures"""
    T = clip.T; out = {}; DROP = {}
    objs = sorted({oi for f in FR for oi, *_ in FR[f]})
    last = {}   # oi -> last MV frame
    for f in sorted(FR):
        nv = []
        for oi, p, k, info in FR[f]:
            d = D[f].get(oi, {}); mv = is_mv(d)
            if mv: last[oi] = f
            s = last.get(oi); guarded = s is not None and T[f] - T[s] <= P['GBT']
            act = info.get('act') if info else None
            slip = None
            def slipped():
                # source lost
                for o2 in M0.get(s, {}):
                    if o2 == oi: continue
                    m_s, m2_s = M0[s][oi], M0[s][o2]
                    if (m_s & m2_s).sum() < P['SRCO'] * max(m2_s.sum(), 1): continue
                    if not any(is_mv(D[g].get(o2, {})) for g in FR if s <= g <= f and o2 in D[g]): continue
                    if o2 not in M0[f]: continue
                    near = cv2.dilate(M0[f][o2].astype(np.uint8), np.ones((2 * P['SRCD'] + 1,) * 2, np.uint8)) > 0
                    if (M0[f][oi] & near).sum() <= P['SRCF'] * max(M0[f][oi].sum(), 1): return f'source {o2} lost (s {s})'
                # appearance vs the last MV frame, in units of the object's own frame-to-frame spread
                ds = D[s].get(oi, {})
                if 'u' in d and 'u' in ds:
                    fs = [g for g in sorted(D) if g <= s and 'u' in D[g].get(oi, {})]
                    sp = [TX.dist(D[a_][oi]['u'], D[b_][oi]['u']) for a_, b_ in zip(fs, fs[1:]) if b_ - a_ == 1]
                    nu = float(np.median(sp)) if sp else 0.0
                    cc = TX.dist(d['u'], ds['u']) / max(P['KM'] * nu, TX.floor_(min(d['n'], ds['n'])), 0.05)
                    if cc > P['SLC']: return f'appearance cc {cc:.2f} (s {s})'
                return None
            keep = k
            if P['GB'] and P['GBK'] and act in ('ws', 'wsb') and guarded and not mv:   # GBK=0: B off (oos71 drops always applied), VE guard + slip unchanged
                slip = slipped()
                if slip is not None: DROP.setdefault(int(f), []).append(int(oi))
                if slip is None:
                    keep = 'same'; cnt['gb_keep'] += 1
                    lg.write(json.dumps(dict(tag=tag, f=int(f), oi=int(oi), act='gb_keep', was=act, last_mv=int(s), a=d.get('a')), default=str) + '\n')
            if P['VE'] and keep is not None and not mv:
                ev = d.get('ev', {}); v = ev.get('verdict')
                sv = v == 'static'
                if v == 'unknown' and ev.get('mov', 0) == 0:   # T72 r2: an outline with any moving segment is not borrowed static
                    wv = [D[g].get(oi, {}).get('ev', {}).get('verdict') for g in range(f - P['VEW'], f + P['VEW'] + 1) if g in D and g != f]
                    sv = 'static' in wv and 'moving' not in wv
                if sv:
                    ok = not guarded
                    if guarded and P['GB']:
                        slip = slip if slip is not None else slipped(); ok = slip is not None
                    elif guarded: ok = False
                    if ok:
                        cnt['ve'] += 1
                        lg.write(json.dumps(dict(tag=tag, f=int(f), oi=int(oi), act='ve', ev=ev, verdict_own=v, last_mv=None if s is None else int(s), slip=slip, a=d.get('a'), was=act), default=str) + '\n')
                        keep = None; DROP.setdefault(int(f), []).append(int(oi))
            if keep is None: continue
            nv.append((oi, p if isinstance(keep, str) else pack(keep)))
        out[f] = nv
    return out, DROP


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN, OUT = os.environ['IN'], os.environ['OUT']; os.makedirs(OUT, exist_ok=True)
    lg = open(os.environ.get('LOG72', f'{OUT}/oos72.jsonl'), 'a'); tt = time.time(); nfr = 0
    cnt = dict(regions=0, ws=0, wsb=0, split=0, split_px=0, gb_keep=0, ve=0)
    for tag in tags:
        clip = C.clip_of(st, tag); t1 = time.time(); nf = 0
        for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
            A = pickle.load(open(fn, 'rb')); nf += A['b'] - A['a'] + 1
            FR, M0, D = {}, {}, {}
            for f in sorted(A['frames']):
                v = A['frames'][f]; allm = [C.up(p) for _, p in v]; FR[f] = []; M0[f] = {}; D[f] = {}
                for j, (oi, p) in enumerate(v):
                    ex = np.zeros((H, W), bool)
                    for jj, mm in enumerate(allm):
                        if jj != j: ex |= mm
                    cnt['regions'] += 1
                    k, info, R = process(clip, f, allm[j], ex)
                    if info and info.get('act'):
                        cnt[info['act']] += 1; cnt['split_px'] += info.get('rem', 0)
                        lg.write(json.dumps(dict(tag=tag, f=int(f), oi=int(oi), a=int(allm[j].sum()), **info), default=str) + '\n')
                    M0[f][oi] = allm[j]
                    D[f][oi] = own_measures(clip, f, allm[j], R, info) if (P['VE'] or P['GB']) else {}
                    FR[f].append((oi, p, None if k is None else ('same' if k is allm[j] else k), info))
                    if os.environ.get('DBG72'): lg.write(json.dumps(dict(tag=tag, f=int(f), oi=int(oi), act='dbg', mv=is_mv(D[f][oi]), **{q: D[f][oi].get(q) for q in ('a', 'bd', 'ev', 'crm')}), default=str) + '\n')
            DROP = {}
            if P['VE'] or P['GB']: fr, DROP = decide(clip, FR, M0, D, lg, tag, cnt)
            else: fr = {f: [(oi, p if isinstance(k, str) else pack(k)) for oi, p, k, _ in v if k is not None] for f, v in FR.items()}
            Bd = dict(A); Bd['frames'] = fr; Bd['oos72'] = dict(P); Bd['drop72'] = DROP
            pickle.dump(Bd, open(f'{OUT}/{os.path.basename(fn)}', 'wb'))
        nfr += nf
        with open(f'{OUT}/time72_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
    print(f'oos72 {st} {len(tags)} tags {nfr} frames {cnt} ev {TT["ev"]:.0f} s desc {TT["desc"]:.0f} s total {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
