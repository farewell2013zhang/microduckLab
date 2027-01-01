"""t77/post77.py SET TAG [TAG ...]: T77 outline post-step on the hold output (design 055 §127), items 4 (TRIM) and 5 (TCON).
Env IN = hold77 output chunk dir, OUT_F = TRIM + TCON, OUT_T = TRIM only, OUT_C = TCON only (each optional), QP = 'K=V,...',
QLOG = jsonl of changes (per region / frame).

Per output region m at frame g the region graph and the multi-lag correspondence verdicts come from rco77lib.outline (= rco73 with no
removals / additions: tex69 texture-statistics regions, each matched as one piece (interior + boundary band) at lags +-2 / 4 (+-8 slow)
against the static projection; verdict S = static at >= 2 distinguishable lags and no moving lag, M = on the object's mover law, U = unknown).
- TRIM (item 4, user 2026-12-31): an inside region r is cut when (a) its texture statistics (palette distribution of the tex69 region, a
  scale larger than the texture element) differ from the mover's body (Hellinger >= DI vs the pooled M regions inside m) AND (b) it does
  not follow the mover's law over several frames: verdict S with >= TS static lags; AND (c) it touches m's outline (spill sits at the
  outer side). Regions moving with the body stay whatever their colour; U stays (unknown is never evidence); uniform faces are U by the
  aperture rule (static set not distinguishable), never cut. Body required (M area >= MVA of m, mover law at >= 2 lags), >= KEEP of m kept,
  the result is the connected part holding the body.
- TCON (item 5): per object (base id) the masks of g -+ 1, 2 are aligned to g (camera rotation + the shift that maximises mask overlap,
  i.e. measured on the part present in both). A px of m that none of the aligned neighbours had and at most one of four has (a transient
  addition) is withheld when its region at g is S (static) or has texture statistics different from the body and is not M; else it stays. A px missing at g that both g - 1
  and g + 1 hold (a transient drop) is put back only if its region at g is M (moves with the body); S or U never fills. Components < MINB px
  are ignored. Both rules need >= 2 neighbour frames."""
import sys, os, glob, pickle, json, time
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t77'); sys.path.insert(0, f'{N}/t66'); sys.path.insert(0, f'{N}/t61e')
os.environ.setdefault('RP', 'REM=0,ADD=0,SEE=0,PROP=0')
import rco77lib as RC
import common61b as C, pf61e as PF
import numpy as np, cv2
PC = PF.P; H, W = C.H, C.W
QP = dict(DI=0.35, TS=3, MVA=0.1, KEEP=0.5, MINB=12, R=10, NB=2, TRIM=1, TCON=1, TCW=0)
for kv in [x for x in os.environ.get('QP', '').split(',') if x]:
    k, v = kv.split('='); QP[k] = type(QP[k])(float(v))
ST = dict(calls=0, trim=0, trim_px=0, add_withheld=0, add_px=0, fill=0, fill_px=0, t=0.0, t_rec=0.0)
k3 = np.ones((3, 3), np.uint8)


def up(p): return np.unpackbits(p)[:H * W].reshape(H, W).astype(bool)


def region_rec(clip, g, m, ex, speed, trk):
    t0 = time.time()
    try: mo, info = RC.outline(clip, g, m, ex, speed, trk, dbg=True)
    except Exception: return None
    ST['t_rec'] += time.time() - t0
    if info is None or 'rec' not in info: return None
    r = info.pop('rec'); r['dl'] = info.get('dl', []); r['mova'] = info.get('mova', 0.0); r['why'] = info.get('why', ''); return r


def full_labels(rec):
    """region label per full-res px of the crop (working scale -> full) and the crop box"""
    y0, y1, x0, x1 = rec['box']; lab = rec['lab'].astype(np.int32)
    if rec['sc'] != 1: lab = cv2.resize(lab, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return lab, (y0, y1, x0, x1)


def verdict_map(rec):
    """full frame maps: 'M' px, 'S' px (region verdicts), inside the crop; elsewhere unknown"""
    lab, (y0, y1, x0, x1) = full_labels(rec); vd = np.array([v for v in rec['verd']] + ['U'])
    Mm = np.zeros((H, W), bool); Sm = np.zeros((H, W), bool); Dm = np.zeros((H, W), bool)
    Mm[y0:y1, x0:x1] = vd[lab] == 'M'; Sm[y0:y1, x0:x1] = vd[lab] == 'S'
    # texture statistics different from the body (M regions inside; no M region: the whole inside part)
    n = len(rec['verd']); ins = np.array(rec['inside'], bool); hc = rec['hc']; cnt = np.asarray(rec['cnt'], float)
    body = ins & (np.array(rec['verd']) == 'M')
    if not body.any(): body = ins
    if body.any():
        hb = (hc[body] * cnt[body, None]).sum(0); hb /= max(hb.sum(), 1e-9)
        dh = np.sqrt(np.maximum(0.0, 1 - np.sqrt(hc * hb[None]).sum(1))); dd = np.append(dh >= QP['DI'], False)
        Dm[y0:y1, x0:x1] = dd[lab]
    return Mm, Sm, Dm


def trim(m, rec):
    """TRIM rule; returns (new mask, info) or (m, None)"""
    if rec is None or len(rec['dl']) < 2: return m, None
    lab, (y0, y1, x0, x1) = full_labels(rec); n = len(rec['verd']); verd = rec['verd']; ins = rec['inside']; hc = rec['hc']; cnt = rec['cnt']
    mr = m[y0:y1, x0:x1]; area = np.bincount(lab[mr].ravel(), minlength=n).astype(float)
    body = [r for r in range(n) if ins[r] and verd[r] == 'M']
    if not body or area[body].sum() < QP['MVA'] * mr.sum(): return m, None
    hb = (hc[body] * area[body, None]).sum(0); hb /= max(hb.sum(), 1e-9)
    edge = mr & ~(cv2.erode(mr.astype(np.uint8), k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    etouch = np.bincount(lab[edge].ravel(), minlength=n)
    cut = []
    for r in range(n):
        if not ins[r] or verd[r] != 'S' or area[r] < 4: continue
        ns_ = sum(1 for k, vd, s, uq, tv in rec['V'][r] if vd == 'S')
        if ns_ < QP['TS']: continue
        dh = float(np.sqrt(max(0.0, 1 - np.sqrt(hc[r] * hb).sum())))
        if dh < QP['DI'] or etouch[r] == 0: continue
        cut.append((r, round(dh, 2), int(area[r])))
    if not cut: return m, None
    out = mr.copy()
    for r, _, _ in cut: out &= lab != r
    bm = np.isin(lab, body) & out
    nc, cc = cv2.connectedComponents(out.astype(np.uint8), connectivity=8); keep = np.unique(cc[bm]); keep = keep[keep > 0]
    out = np.isin(cc, keep) if len(keep) else out
    if out.sum() < QP['KEEP'] * mr.sum(): return m, dict(guard=1, cut=cut)
    res = m.copy(); res[y0:y1, x0:x1] = out
    return res, dict(cut=cut, px=int((m & ~res).sum()))


def align(clip, a, ma, b, mb):
    """mask a of frame a warped into frame b (camera rotation) and shifted by the overlap-maximising shift (within R)"""
    Hm, _, _ = PC.rot_H(clip, b, a)
    wa = cv2.warpPerspective(ma.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    if not wa.any() or not mb.any(): return wa
    R_ = int(QP['R']); ys, xs = np.nonzero(wa | mb)
    y0, y1, x0, x1 = max(ys.min() - R_ - 2, 0), min(ys.max() + R_ + 3, H), max(xs.min() - R_ - 2, 0), min(xs.max() + R_ + 3, W)
    A_ = wa[y0:y1, x0:x1].astype(np.float32); B_ = mb[y0:y1, x0:x1].astype(np.float32)
    cc = np.fft.irfft2(np.fft.rfft2(B_) * np.conj(np.fft.rfft2(A_)), s=A_.shape); hh, ww = A_.shape; best = (-1, 0, 0)
    for sy in range(-R_, R_ + 1):
        for sx in range(-R_, R_ + 1):
            v = cc[sy % hh, sx % ww]
            if v > best[0] + 1e-6 or (abs(v - best[0]) <= 1e-6 and abs(sx) + abs(sy) < abs(best[1]) + abs(best[2])): best = (v, sx, sy)
    return cv2.warpAffine(wa.astype(np.uint8), np.float32([[1, 0, best[1]], [0, 1, best[2]]]), (W, H), flags=cv2.INTER_NEAREST) > 0


def comps(mask):
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [cc == i for i in range(1, n) if st[i, 4] >= QP['MINB']]


def tcon(clip, seq, VM):
    """seq: {g: mask} of one object (base id); VM: {g: (Mmap, Smap) or None}. Returns {g: (new mask, info)} for changed frames."""
    out = {}
    for g in sorted(seq):
        m = seq[g]; nb = {h: seq[h] for h in (g - 2, g - 1, g + 1, g + 2) if h in seq}
        if g - 1 not in nb or g + 1 not in nb or len(nb) < QP['NB']: continue
        al = {h: align(clip, h, mh, g, m) for h, mh in nb.items()}
        cntn = sum(al[h].astype(np.int32) for h in al)
        vm = VM.get(g); Mm, Sm, Dm = vm if vm is not None else (np.zeros((H, W), bool),) * 3
        new = m.copy(); info = {}
        tr = m & ~al[g - 1] & ~al[g + 1] & (cntn <= 1)
        wh = 0
        for c in comps(tr):
            # withheld only on evidence that it is not the mover: static, or texture different from the body and not on its law
            ev = Sm if QP['TCW'] == 0 else (Sm | (Dm & ~Mm))     # TCW 0: static evidence only; 1: also different texture and not on the law
            if (c & ev).sum() < 0.5 * c.sum(): continue
            new &= ~c; wh += int(c.sum())
        if wh: info['withheld'] = wh
        dr = ~m & al[g - 1] & al[g + 1] & (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        fl = 0
        for c in comps(dr):
            if (c & Mm).sum() >= 0.5 * c.sum(): new |= c; fl += int(c.sum())
        if fl: info['filled'] = fl
        if info and new.sum() >= 0.5 * m.sum(): out[g] = (new, info)
    return out


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    IN = os.environ['IN']; OD = {k: os.environ.get(k) for k in ('OUT_F', 'OUT_T', 'OUT_C') if os.environ.get(k)}
    for d in OD.values(): os.makedirs(d, exist_ok=True)
    ql = open(os.environ['QLOG'], 'a') if os.environ.get('QLOG') else None; tt = time.time(); nfr = 0
    for tag in tags:
        clip = C.clip_of(st, tag); t1 = time.time(); fns = sorted(glob.glob(f'{IN}/{tag}_*.pkl')); CH = {fn: pickle.load(open(fn, 'rb')) for fn in fns}
        FR = {}
        for fn, A in CH.items():
            nfr += A['b'] - A['a'] + 1
            for f, v in A['frames'].items(): FR[f] = [(oi, up(p)) for oi, p in v]
        tr = {}
        for f, v in FR.items():
            for oi, mm in v: tr.setdefault(oi % 100000, {}).setdefault(f, []).append(mm)
        cen = {b: {f: (lambda ys_xs: (ys_xs[1].mean(), ys_xs[0].mean()) if len(ys_xs[0]) else None)(np.nonzero(np.any(ms, 0))) for f, ms in d.items()} for b, d in tr.items()}
        # ---- per region: region record (verdicts), TRIM
        REC = {}; TRM = {}
        for f in sorted(FR):
            v = FR[f]
            for j, (oi, mm) in enumerate(v):
                ST['calls'] += 1; ex = np.zeros((H, W), bool)
                for jj, (_, m2) in enumerate(v):
                    if jj != j: ex |= m2
                b = oi % 100000; c_ = cen[b]; sp = []
                for d in (-2, -1, 1, 2):
                    if c_.get(f) is not None and c_.get(f + d) is not None: sp.append(np.hypot(c_[f][0] - c_[f + d][0], c_[f][1] - c_[f + d][1]) / abs(d))
                speed = float(np.median(sp)) if sp else 2.0
                trk = {h: c_[h] for h in range(f - 8, f + 9) if h in c_ and c_[h] is not None}
                if f not in trk: continue
                rec = region_rec(clip, f, mm, ex, speed, trk); REC[(f, j)] = rec
                if QP['TRIM']:
                    mt, inf = trim(mm, rec)
                    if inf is not None and ql: ql.write(json.dumps(dict(tag=tag, g=int(f), obj=int(oi), step='trim', **{k: v_ for k, v_ in inf.items()})) + '\n')
                    if inf is not None and inf.get('px'): TRM[(f, j)] = mt; ST['trim'] += 1; ST['trim_px'] += inf['px']
        # ---- TCON per base id on (a) trimmed masks (OUT_F) and (b) untrimmed (OUT_C)
        def run_tcon(use_trim):
            res = {}
            byb = {}
            for f, v in FR.items():
                for j, (oi, mm) in enumerate(v):
                    m_ = TRM.get((f, j), mm) if use_trim else mm
                    byb.setdefault(oi % 100000, {}).setdefault(f, []).append((j, m_))
            for b, d in byb.items():
                seq = {f: np.any([m_ for _, m_ in L], 0) for f, L in d.items()}; VM = {}
                for f, L in d.items():
                    Mm = np.zeros((H, W), bool); Sm = np.zeros((H, W), bool); Dm = np.zeros((H, W), bool)
                    for j, _ in L:
                        r_ = REC.get((f, j))
                        if r_ is not None: a_, b_, c_ = verdict_map(r_); Mm |= a_; Sm |= b_; Dm |= c_
                    VM[f] = (Mm & ~Sm, Sm, Dm)
                ch = tcon(clip, seq, VM)
                for f, (new, inf) in ch.items():
                    L = d[f]; big = max(range(len(L)), key=lambda i: L[i][1].sum())
                    for i, (j, m_) in enumerate(L):
                        nm_ = (m_ & new) | ((new & ~seq[f]) if i == big else False)
                        res[(f, j)] = nm_
                    if ql: ql.write(json.dumps(dict(tag=tag, g=int(f), base=int(b), step='tcon' + ('_t' if use_trim else ''), **inf)) + '\n')
                    ST['add_withheld'] += 1 if inf.get('withheld') else 0; ST['add_px'] += inf.get('withheld', 0); ST['fill'] += 1 if inf.get('filled') else 0; ST['fill_px'] += inf.get('filled', 0)
            return res
        VAR = {}
        if 'OUT_T' in OD: VAR['OUT_T'] = TRM
        if 'OUT_F' in OD and QP['TCON']: TF = run_tcon(True); VAR['OUT_F'] = {**TRM, **TF}
        if 'OUT_C' in OD and QP['TCON']: VAR['OUT_C'] = run_tcon(False)
        for k, mods in VAR.items():
            for fn, A in CH.items():
                fr = {}
                for f, v in A['frames'].items():
                    nv = []
                    for j, (oi, p) in enumerate(v):
                        mm = mods.get((f, j))
                        if mm is None: nv.append((oi, p))
                        elif mm.sum() >= 4: nv.append((oi, np.packbits(mm.ravel())))
                    fr[f] = nv
                Bd = dict(A); Bd['frames'] = fr; Bd['post77'] = dict(QP, var=k); pickle.dump(Bd, open(f'{OD[k]}/{os.path.basename(fn)}', 'wb'))
        nf = sum(A['b'] - A['a'] + 1 for A in CH.values())
        for d in OD.values():
            with open(f'{d}/time77p_{tag}.txt', 'w') as fh: fh.write(f'{time.time() - t1:.2f} {nf}\n')
        if ql: ql.flush()
    print(f'post77 {st} {len(tags)} tags {nfr} frames {json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in ST.items()})} {time.time() - tt:.0f} s', flush=True)


if __name__ == '__main__':
    main()
