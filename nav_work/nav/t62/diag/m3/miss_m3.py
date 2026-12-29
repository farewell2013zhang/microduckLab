"""t62/diag/miss62.py SETNAME OUTJSON : T62 step-1 miss diagnosis. Every MOVING frame (dsc61e rule: truth npx >= 40, speed > 0.1 m/s, case
windows, pok, not clipped; yard: per animal apx >= 40, spd > 0.1, case windows) of the dev sets is described by measurable properties and by
whether the baseline final output (T61e C12_S3+S4), the raw ALL detector output (by source main / S3 / S4) and NEW hit it.
Hit = dsc61e / score61e rule (region (m & truth dil 9) >= 0.3 |m| or >= 75 px, not a false region).
Properties: size (truth half px), image speed (rotation-compensated truth centroid shift px/frame, f-1 -> f), raw image speed, camera
rotation deg/frame and translation cm/frame (pose, f-1 -> f), mover distance (m, twin/sim), contrast dE (Lab mean truth vs ring 2-7 px),
texture (grey std inside), border (truth within 3 px of the image border), partial (npx < 0.6 max npx over f-3..f+3 or >= 2 truth
components >= 10 px), start (speed < 0.1 within f-8..f-1), stop (speed < 0.1 within f+1..f+8), frame mean lightness L.
SETS: tw (twin s280+s281), simdev (sim real s310 + s321), dP (probe), dY (old yard y60c + y60f). Env FIN = final dir override."""
import sys, os, glob, pickle, json, re
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t62'
setn, outj = sys.argv[1], sys.argv[2]
ALL = 'NEW+S1+S2+S3+S4+OVX=0'
CFG = dict(
    tw=dict(kind='t59', tags=['t59a_l_s280', 't59b_l_s281'], fin=f'{D}/out/dev/base/tw/main1/C12_S3+S4', raw=f'{N}/t61/out/sets/fresh59/{ALL}', new=f'{N}/t59/out/sets/fresh59/NEW'),
    simdev=dict(kind='t59', tags=['vs59rea_room_wood_ball_s310', 'vs59rea_boxes_tile_cardboard_s321'], fin=f'{N}/t61e/out/final/sim/main1/C12_S3+S4', raw=f'{N}/t61/out/sets/sim/{ALL}', new=f'{N}/t59/out/sets/sim/NEW'),
    dP=dict(kind='twin', tags=['t42v_l_s217', 't42v_l_s218', 't42v_l_s233'], fin=f'{D}/out/dev/base/dP/main1/C12_S3+S4', raw=f'{N}/t61b/out/sets/dP/{ALL}', new=f'{N}/t61/out/ref/probe58'),
    m3sim=dict(kind='t59', tags=['vs59rea_hall_wood_window_s321', 'vs59seq_carpet_rolling_s300'], fin=f'{D}/out/final/sim/main1/C12_S3+S4', raw=f'{D}/out/sets/m3_sim/NEW+S1+S2+S3+S4+OVX=0+CVR', new=f'{N}/t59/out/sets/sim/NEW'),
    m3yard=dict(kind='yard', td=f'{N}/t61', root='yard61', tags=['y61c_l_s603'], fin=f'{D}/out/final/yard61/main1/C12_S3+S4', raw=f'{D}/out/sets/m3_yard/NEW+S1+S2+S3+S4+OVX=0+CVR', new=f'{D}/out/final/yard61/main1/C12_S3+S4'),
    dY=dict(kind='yard', tags=['y60c_l_s603', 'y60f_l_s606'], fin=f'{D}/out/dev/base/dY/main1/C12_S3+S4', raw=f'{N}/t61b/out/sets/dY/{ALL}', new=f'{N}/t60/out/sets/yard/NEW'),
)[setn]
if os.environ.get('FIN'): CFG['fin'] = os.environ['FIN']
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK, eval53 as E, clip51 as CL
import common61b as CB
if CFG['kind'] == 't59': import sc59; import truth59 as TR
elif CFG['kind'] == 'twin': import truth58 as TR
if CFG['kind'] != 'yard': TR.patch(M)
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def up(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def load(d, tag, src=False):
    FR = {}; SRC = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        if src: sc = CB.objsrc(c)
        for f in range(c['a'], c['b'] + 1): FR.setdefault(f, [])
        for f, v in c['frames'].items():
            FR[f] = [(oi, p) for oi, p in v]
            if src: SRC.update({(f, oi): sc.get(oi, 'main') for oi, _ in v})
    return FR, SRC
def hits(regs, tm, ids=None):
    d8 = cv2.dilate(tm.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tm.astype(np.uint8), K17) > 0; out = []
    for j, m in enumerate(regs):
        ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
        if ar and i16 >= 0.1 * ar and (i8 >= 0.3 * ar or i8 >= 75): out.append(j if ids is None else ids[j])
    return out
def rotang(R): return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
def feats(clip, img, tm, f, TH, sp_of, npx_of, dist):
    ys, xs = np.nonzero(tm); c = np.array([xs.mean(), ys.mean()])
    out = dict(size=int(tm.sum()))
    tp = TH(f - 1)
    if tp.sum() >= 10 and f >= 1:
        y0, x0 = np.nonzero(tp); c0 = np.array([x0.mean(), y0.mean(), 1.0])
        R_, t_ = clip.rel(f - 1, f); Hm = M.KH @ R_ @ np.linalg.inv(M.KH); w = Hm @ c0; w = w[:2] / w[2]
        out['vimg'] = float(np.hypot(*(c - w))); out['vraw'] = float(np.hypot(*(c - c0[:2])))
        out['crot'] = rotang(R_); out['ctr'] = float(100 * np.linalg.norm(t_))
    else: out.update(vimg=None, vraw=None, crot=None, ctr=None)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ring = (cv2.dilate(tm.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~(cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    out['dE'] = float(np.linalg.norm(lab[tm].mean(0) - lab[ring].mean(0))) if ring.sum() >= 10 else None
    out['tex'] = float(g[tm].std()); out['texr'] = float(g[ring].std()) if ring.sum() >= 10 else None
    out['L'] = float(lab[..., 0].mean())
    out['border'] = bool(xs.min() <= 3 or ys.min() <= 3 or xs.max() >= M.W - 4 or ys.max() >= M.H - 4)
    n, _, st, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8), 8)
    mx = max(npx_of(g_) for g_ in range(f - 3, f + 4))
    out['partial'] = bool(npx_of(f) < 0.6 * mx or sum(st[1:, 4] >= 10) >= 2)
    out['start'] = bool(min(sp_of(g_) for g_ in range(f - 8, f)) < 0.1); out['stop'] = bool(min(sp_of(g_) for g_ in range(f + 1, f + 9)) < 0.1)
    out['dist'] = dist; out['cx'] = float(c[0]); out['cy'] = float(c[1])
    return out
rows = []
for tag in CFG['tags']:
    FIN, _ = load(CFG['fin'], tag); RAW, SRC = load(CFG['raw'], tag, True); NEW, _ = load(CFG['new'], tag)
    if CFG['kind'] == 'yard':
        CB.setroot(CFG.get('root','dY'), tag); clip = M.Clip(tag); TD = CFG.get('td', f'{N}/t60')
        ST = np.load(f'{TD}/truth/{tag}.stats.npz'); apx, spd = ST['apx'], ST['spd']; na = apx.shape[1]; T = clip.T
        cases = json.load(open(f'{TD}/root/diag45/out/{tag}.cases45.json'))['cases']; ev = set()
        for c in cases:
            i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + 1.0 + 1e-6)); ev.update(f for f in range(i0, i1 + 1) if f in FIN)
        CLc = {}
        def cl_(g):
            if g not in CLc:
                p = f'{TD}/truth/{tag}/{g:06d}.png'; c_ = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
                CLc[g] = c_
                if len(CLc) > 60: CLc.pop(next(iter(CLc)))
            return CLc[g]
        def half(m): return cv2.resize(m.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
        units = []
        for f in sorted(ev):
            for k in range(na):
                if apx[f, k] >= 40 and spd[k, f] > 0.1: units.append((f, k))
        for f, k in units:
            c0 = cl_(f)
            if c0 is None: continue
            tm = half(c0 == 10 + k)
            if tm.sum() < 3: continue
            def TH(g, k=k):
                cc = cl_(g) if 0 <= g < clip.n else None
                return half(cc == 10 + k) if cc is not None else np.zeros((M.H, M.W), bool)
            r = feats(clip, clip.img(f), tm, f, TH, lambda g, k=k: float(spd[k, g]) if 0 <= g < spd.shape[1] else 0.0, lambda g, k=k: float(apx[g, k]) if 0 <= g < len(apx) else 0.0, None)
            fr = [up(p) for _, p in FIN.get(f, [])]; rr = RAW.get(f, []); nr = NEW.get(f, [])
            r.update(set=setn, tag=tag, f=int(f), k=int(k), sp=float(spd[k, f]), hit=bool(hits(fr, tm)),
                     raw=[SRC.get((f, oi), 'main') for oi in hits([up(p) for _, p in rr], tm, [oi for oi, _ in rr])], rawid=[int(oi) for oi in hits([up(p) for _, p in rr], tm, [oi for oi, _ in rr])],
                     new=bool(hits([up(p) for _, p in nr], tm)))
            rows.append(r)
        continue
    if CFG['kind'] == 't59': CB.setroot('sim', tag); M.N = f'{N}/t59/root'
    clip = M.Clip(tag); T = clip.T; S = TR.seg(tag); Z = clip.Z
    ev = set()
    for c in E.cases_of(tag):
        for Wd in (0.5, 1.0):
            i0, i1 = E.windows(tag, T, c, Wd); ev.update(f for f in range(i0, i1 + 1) if f in FIN and f in NEW and S['pok'][f] and not CL.clipped(tag, f))
    THc = {}
    def TH(g):
        if g not in THc:
            THc[g] = LK.truth_half(S, Z, g, R4) if 0 <= g < clip.n else np.zeros((M.H, M.W), bool)
            if len(THc) > 80: THc.pop(next(iter(THc)))
        return THc[g]
    for f in sorted(ev):
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f])
        if not (npx >= 40 and sp > 0.1): continue
        tm = TH(f)
        if tm.sum() < 3: continue
        r = feats(clip, clip.img(f), tm, f, TH, lambda g: float(Z['tspeed'][g]) if 0 <= g < clip.n else 0.0, lambda g: float(Z['npx'][g]) if 0 <= g < clip.n else 0.0, float(Z['dist'][f]))
        fr = [up(p) for _, p in FIN.get(f, [])]; rr = RAW.get(f, []); nr = NEW.get(f, [])
        r.update(set=setn, tag=tag, f=int(f), k=0, sp=sp, npx=npx, hit=bool(hits(fr, tm)), raw=[SRC.get((f, oi), 'main') for oi in hits([up(p) for _, p in rr], tm, [oi for oi, _ in rr])], rawid=[int(oi) for oi in hits([up(p) for _, p in rr], tm, [oi for oi, _ in rr])],
                 new=bool(hits([up(p) for _, p in nr], tm)))
        rows.append(r)
json.dump(rows, open(outj, 'w'))
h = sum(r['hit'] for r in rows); print(setn, 'moving', len(rows), 'hit', h, 'raw-hit', sum(bool(r['raw']) for r in rows), 'new', sum(r['new'] for r in rows))
