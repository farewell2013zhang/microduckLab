"""T18 partB ana.py TAG: why does epi fire on static objects? For the frames in depth_TAG.npz (truth depth at truth pose):
epi score (vpy.epi_score, same call as trk_r17 / t13a cache) under camera-step variants, and an ORACLE depth-consistent
residual (truth depth: the static scene's flow is known; warp the past frames into now and score the residual like epi).
Variants: rec (logged step = cache), tru (truth FK step + truth floor), trR (truth rot + logged transl), trT (logged rot +
truth transl), sf (stepfix SF_MAXDEG=0.6 on logged), real (t15 realistic sensor step).
Oracle: O_tru, O_rec, O_sf, O_real (truth depth + that step), plus O_tru_noocc (no z-buffer occlusion test).
Out: ana_TAG.npz (pixel sample stride 3, blob table, frame table). Run with the vision-sim venv."""
import sys, os, json, collections
os.environ.setdefault('SF_MAXDEG', '0.6')
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t9/vpy_t9')
for p in ('t7q', 't7g', 't7', 't15'): sys.path.insert(0, f'{N}/{p}')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
import vpy, common, epi_cue as EC, stepfix as SF
from truth import truth_v
tag = sys.argv[1]; RUNS = f'{N}/t9/runs'
common.RUNS = RUNS; _ld = common.load; common.load = lambda t, runs=RUNS: _ld(t, runs)
NW, NH = 90, 160
Kn = common.K.astype(float).copy(); Kn[:2] *= NW / 360.0
f64 = lambda x: np.ascontiguousarray(x, np.float64)
DZ = np.load(f'depth_{tag}.npz'); sel = {int(i): j for j, i in enumerate(DZ['i'])}
gn = DZ['gnames']
gcls = np.array([0 if ('floor' in s or 'rug' in s) else 1 if (s.startswith('world/wall') or s.startswith('world/w') and s[7:8].isupper()) else 2 for s in gn] + [3])  # -1 -> 3 none
RS = np.load(f'{N}/t15/res/rs_{tag}.npz'); Rt, Ct, Rr, Cr = RS['Rt_cv'], RS['Ct'], RS['Rr_cv'], RS['Cr']
TZ = np.load(f'{RUNS}/{tag}.truth.npz')
# cache index
import glob
cidx = {}
for f in sorted(glob.glob(f'{N}/t13a/cache/{tag}.c*.npz')):
    z = np.load(f)
    for j in range(int(z['n'])):
        if int(z[f'i_{j}']) in sel: cidx[int(z[f'i_{j}'])] = (f, j)


def cache(i):
    f, j = cidx[i]; z = np.load(f)
    m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(z[f'shape_{j}']))].reshape(tuple(z[f'shape_{j}']))
    return m, z[f'scs_{j}'].astype(np.float32)


def step(Ra, Ca, Rb, Cb):   # into a from b
    return Ra.T @ Rb, Ra.T @ (Cb - Ca)


def epi(hist, key):
    """hist: list of dicts oldest first (last = now); key selects the step/floor variant."""
    HF = [h['small'] for h in hist]; HSs = [h['st'][key] for h in hist]; HLs = [h['fl'][key] for h in hist]
    past = mid = None
    if len(HF) >= 3 and HSs[-1] is not None:
        _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(HF, HSs, HLs)
    cv = lambda q: None if q is None else (q[0], f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
    rel, stp = HSs[-1]; nf, hf = HLs[-2]
    s, c1 = vpy.epi_score(HF[-1], HF[-2], f64(rel), f64(stp), f64(nf), float(hf), f64(Kn), cv(past), cv(mid))
    s = np.log1p(s).astype(np.float32); c1 = np.log1p(c1).astype(np.float32)   # same rounding path as the cache
    return (np.expm1(s) * np.minimum(np.expm1(c1), 1.0)).astype(np.float32), HSs, past is not None


uu, vv = np.meshgrid(np.arange(NW, dtype=np.float32), np.arange(NH, dtype=np.float32))
RAY = np.stack([(uu - Kn[0, 2]) / Kn[0, 0], (vv - Kn[1, 2]) / Kn[1, 1], np.ones_like(uu)], -1)


def oracle_pair(now, prev, R, t, Z, occ=True, dfrac=0.05):
    """Residual of now vs prev warped by the static-scene flow from truth depth Z (now's z-depth) and step X_now = R X_prev + t."""
    Xn = RAY * Z[..., None]
    Xp = (Xn - t) @ R           # R^T (Xn - t) row-wise
    zp = Xp[..., 2]
    ok = zp > 0.02
    up = Kn[0, 0] * Xp[..., 0] / np.maximum(zp, 1e-3) + Kn[0, 2]; vp = Kn[1, 1] * Xp[..., 1] / np.maximum(zp, 1e-3) + Kn[1, 2]
    ok &= (up >= 0.5) & (up <= NW - 1.5) & (vp >= 0.5) & (vp <= NH - 1.5)
    if occ:   # z-buffer: a now pixel hidden in prev by another now pixel that lands on the same prev pixel nearer
        iu = np.clip(np.round(up).astype(int), 0, NW - 1); iv = np.clip(np.round(vp).astype(int), 0, NH - 1)
        zb = np.full((NH, NW), np.inf, np.float32)
        np.minimum.at(zb, (iv[ok], iu[ok]), zp[ok])
        zb = cv2.erode(zb, np.ones((3, 3), np.uint8))   # splat gaps
        with np.errstate(over='ignore'): ok &= zp <= zb[iv, iu] * 1.05 + 0.02
    nowf = now.astype(np.float32); prevf = prev.astype(np.float32)
    sig = max(EC.noise_sigma(cv2.cvtColor(now, cv2.COLOR_RGB2GRAY)), EC.SIGMA_FLOOR)
    a = cv2.GaussianBlur(nowf, (0, 0), EC.BLUR); pb = cv2.GaussianBlur(prevf, (0, 0), EC.BLUR)
    b = cv2.remap(pb, up.astype(np.float32), vp.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b = EC.robust_gain(a, b, ok)
    sig_b = max(sig * 0.3, EC.IT_SIGMA_FLOOR)
    It = a - b; g = 0.5 * (a + b)
    gx = np.stack([cv2.Sobel(a[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8 for c in range(3)], -1)
    gy = np.stack([cv2.Sobel(a[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8 for c in range(3)], -1)
    gm = np.sqrt(gx * gx + gy * gy)
    # tolerance: as epi (TAU + 10 % of the rotation shift) + dfrac of the translation flow (depth error)
    Hr = Kn @ R @ np.linalg.inv(Kn)
    den = Hr[2, 0] * uu + Hr[2, 1] * vv + Hr[2, 2]
    # rotation-only position of the prev pixel seen at now (inverse of Hr): shift size
    rs = np.hypot((Hr[0, 0] * uu + Hr[0, 1] * vv + Hr[0, 2]) / den - uu, (Hr[1, 0] * uu + Hr[1, 1] * vv + Hr[1, 2]) / den - vv)
    Xr = RAY @ R             # pure rotation back
    ur = Kn[0, 0] * Xr[..., 0] / np.maximum(Xr[..., 2], 1e-3) + Kn[0, 2]; vr = Kn[1, 1] * Xr[..., 1] / np.maximum(Xr[..., 2], 1e-3) + Kn[1, 2]
    ft = np.hypot(up - ur, vp - vr)
    tau = EC.TAU + EC.ROT_FRAC * rs + dfrac * ft
    rr = np.maximum(np.abs(It) - gm * tau[..., None] - EC.PHOTO_TOL * g, 0)
    z = np.sqrt((rr * rr).mean(-1)) / (np.sqrt(2) * sig_b)
    conf = np.sqrt((gm * gm).mean(-1)) / (np.sqrt(2) * sig_b)
    conf = np.where(ok, conf, 0.0); z = np.where(ok, z, 0.0)
    return z, conf, ft


def oracle(hist, key, Z, occ=True):
    """max(z_1, min(z_long, z_mid)) with the same history choice as epi (history_pairs on that step variant)."""
    HSs = [h['st'][key] for h in hist]
    R1, t1 = HSs[-1]
    z1, c1, ft = oracle_pair(hist[-1]['small'], hist[-2]['small'], R1, t1, Z, occ)
    back = []
    for j in range(len(hist) - 1, max(len(hist) - 1 - EC.LONG_CAP, 0), -1):
        if HSs[j] is None: break
        back.append(HSs[j])
    k, Rk, tk = EC.long_pair(back)
    zz = z1
    if k >= 2:
        zl, cl, _ = oracle_pair(hist[-1]['small'], hist[-1 - k]['small'], Rk, tk, Z, occ)
        m = k // 2
        if m >= 2:
            Rm, tm = EC.compose(list(reversed(back[:m])))
            zm, cm, _ = oracle_pair(hist[-1]['small'], hist[-1 - m]['small'], Rm, tm, Z, occ)
            zl = np.minimum(zl, np.where(cm > 0, zm, zl))
        zz = np.maximum(z1, zl)
    return (zz * np.minimum(c1, 1.0)).astype(np.float32), ft


import re
_X = open('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/apartment.xml').read()
_mr = {a: float(b) for a, b in re.findall(r'<material name="(\w+)"[^>]*reflectance="([\d.]+)"', _X)}
_gm = {a: b for a, b in re.findall(r'<geom name="(\w+)"[^>]*material="(\w+)"', _X)}
_gm.update({b: a for a, b in re.findall(r'<geom[^>]*material="(\w+)"[^>]*name="(\w+)"', _X)})
REF = np.array([_mr.get(_gm.get(s.split('/')[-1], ''), 0.0) for s in gn] + [0.0])
KEYS = ['rec', 'tru', 'trR', 'trT', 'sf', 'real']
OKEYS = ['O_tru', 'O_rec', 'O_sf', 'O_real', 'O_tru_noocc']
hist = collections.deque(maxlen=8)
sfg_prev = None; prevfl = None
PX = collections.defaultdict(list); BL = collections.defaultdict(list); FT = collections.defaultdict(list)
draws = {}
DRAW_I = set(int(a) for a in os.environ.get('DRAW_I', '').split(',') if a)
nchk = []
for fr in common.frames(tag, 0, int(os.environ.get('LIM', '0')) or None):
    i = fr['i']
    small = cv2.resize(cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), (NW, NH), interpolation=cv2.INTER_AREA)
    gray = cv2.resize(cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2GRAY), (NW, NH), interpolation=cv2.INTER_AREA).astype(np.float32)
    gap = fr['gap']
    fl = {'rec': (fr['normal'], fr['height'])}
    fl['tru'] = (Rt[i].T @ np.array([0, 0, -1.0]), float(Ct[i][2])); fl['real'] = (Rr[i].T @ np.array([0, 0, -1.0]), float(Cr[i][2]))
    fl['trR'] = fl['trT'] = fl['sf'] = fl['rec']
    st = {}
    if gap:
        st = {k: None for k in KEYS}
    else:
        st['rec'] = (fr['rel'], fr['stp']); st['tru'] = step(Rt[i], Ct[i], Rt[i - 1], Ct[i - 1]); st['real'] = step(Rr[i], Cr[i], Rr[i - 1], Cr[i - 1])
        st['trR'] = (st['tru'][0], fr['stp']); st['trT'] = (fr['rel'], st['tru'][1])
        if sfg_prev is not None and prevfl is not None:
            R_, _ = SF.refine(sfg_prev, gray.copy(), fr['rel'], fr['stp'], prevfl[0], prevfl[1], Kn)
            st['sf'] = (R_, fr['stp'])
        else:
            st['sf'] = st['rec']
    sfg_prev = gray; prevfl = (fr['normal'], fr['height'])
    hist.append(dict(small=small, st=st, fl=fl))
    if i not in sel or i not in cidx or gap or len(hist) < 2: continue
    j = sel[i]
    Z = DZ['dep'][j].astype(np.float32); G = DZ['geom'][j].astype(int)
    Z = np.where(G < 0, 50.0, Z)   # sky / none: far
    m_full, scs_c = cache(i)
    tm, amb = truth_v(fr['bgr'], TZ, i)
    if amb: continue
    tmn = cv2.resize(tm.astype(np.uint8), (NW, NH), interpolation=cv2.INTER_AREA) > 0
    tmd = cv2.dilate(tmn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # +2 px
    tmd5 = cv2.dilate(tmn.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0  # +5 px
    sc = {}
    for k in KEYS:
        sc[k], _hs, hl = epi(list(hist), k)
    nchk.append(float(np.abs(sc['rec'] - scs_c).max()))
    for k in OKEYS:
        base = k[2:].replace('_noocc', '')
        sc[k], ft = oracle(list(hist), base, Z, occ=not k.endswith('noocc'))
    # 3D: world height of each pixel's point (truth pose)
    Xw = (RAY * Z[..., None]) @ Rt[i].T + Ct[i]
    hgt = Xw[..., 2]
    lz = np.log(np.maximum(Z, 0.05))
    edge = (cv2.dilate(lz, np.ones((3, 3), np.uint8)) - cv2.erode(lz, np.ones((3, 3), np.uint8))) > np.log(1.15)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # within 2 px of a depth jump
    cls = gcls[G]
    Rtru, ttru = hist[-1]['st']['tru']; Rrec, trec = hist[-1]['st']['rec']
    rotd = float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rtru)[0])))
    rerr = float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rrec @ Rtru.T)[0])))
    rerr_sf = float(np.degrees(np.linalg.norm(cv2.Rodrigues(hist[-1]['st']['sf'][0] @ Rtru.T)[0])))
    FT['i'].append(i); FT['rot'].append(rotd); FT['tn'].append(float(np.linalg.norm(ttru))); FT['terr'].append(float(np.linalg.norm(trec - ttru)))
    FT['rerr'].append(rerr); FT['rerr_sf'].append(rerr_sf); FT['mover'].append(int(tmn.sum())); FT['hl'].append(int(hl))
    FT['tdir'].append(float(np.degrees(np.arccos(np.clip(trec @ ttru / max(np.linalg.norm(trec) * np.linalg.norm(ttru), 1e-9), -1, 1)))) if np.linalg.norm(ttru) > 1e-3 else np.nan)
    FT['dist'].append(float(TZ['dist'][i])); FT['box'].append([TZ[k][i] for k in ('x0', 'y0', 'x1', 'y1')])
    FT['speed'].append(float(TZ['speed'][i])); FT['still'].append(float(TZ['still_s'][i]))
    # pixel sample (stride 3)
    ss = (slice(1, None, 3), slice(1, None, 3))
    lab = np.where(tmn, 1, np.where(tmd5, 2, 0))   # 1 mover, 2 mover band, 0 static
    for k in KEYS + OKEYS: PX[k].append(sc[k][ss].ravel().astype(np.float16))
    PX['lab'].append(lab[ss].ravel().astype(np.int8)); PX['h'].append(hgt[ss].ravel().astype(np.float16)); PX['Z'].append(Z[ss].ravel().astype(np.float16))
    PX['edge'].append(edge[ss].ravel()); PX['cls'].append(cls[ss].ravel().astype(np.int8)); PX['ref'].append(REF[G][ss].ravel().astype(np.float16)); PX['ft'].append(np.minimum(ft[ss].ravel(), 999).astype(np.float16))
    PX['fi'].append(np.full(lab[ss].size, len(FT['i']) - 1, np.int32)); PX['row'].append(np.repeat(np.arange(1, NH, 3), len(range(1, NW, 3))).astype(np.int16))
    # blobs: cache net mask (pre F1 gate) at net res
    mn = cv2.resize(m_full.astype(np.uint8), (NW, NH), interpolation=cv2.INTER_AREA) > 0
    nb, lb = cv2.connectedComponents(mn.astype(np.uint8), connectivity=8)
    for b in range(1, nb):
        bm = lb == b; a = int(bm.sum())
        if a < 4: continue
        ov = (bm & tmd).sum() / a
        lbl = 1 if ov >= 0.5 else (0 if not (bm & tmd5).any() else -1)
        BL['fi'].append(len(FT['i']) - 1); BL['i'].append(i); BL['area'].append(a); BL['lab'].append(lbl)
        for k in KEYS + OKEYS: BL[k].append(float(sc[k][bm].mean()))
        BL['cache'].append(float(scs_c[bm].mean()))
        BL['h'].append(float(np.median(hgt[bm]))); BL['Z'].append(float(np.median(Z[bm]))); BL['edge'].append(float(edge[bm].mean()))
        ys_, xs_ = np.nonzero(bm); BL['bb'].append([xs_.min(), ys_.min(), xs_.max(), ys_.max()])
        BL['cls'].append(int(np.bincount(cls[bm], minlength=4).argmax())); BL['hmax'].append(float(np.percentile(hgt[bm], 90)))
    if i in DRAW_I:
        draws[i] = dict(small=small, rec=sc['rec'], O_rec=sc['O_rec'], O_tru=sc['O_tru'], tru=sc['tru'], tm=tmn, net=mn, Z=Z)
out = {f'px_{k}': np.concatenate(v) for k, v in PX.items()}
out.update({f'bl_{k}': np.array(v) for k, v in BL.items()}); out.update({f'ft_{k}': np.array(v) for k, v in FT.items()})
np.savez_compressed(f'ana_{tag}.npz', **out)
if draws:
    np.savez_compressed(f'draw_{tag}.npz', **{f'{k}_{i}': v for i, d in draws.items() for k, v in d.items()}, ids=np.array(sorted(draws)))
print(tag, 'frames', len(FT['i']), 'blobs', len(BL['i']), 'cache-vs-recompute max|d| p50/p99/max', np.percentile(nchk, [50, 99, 100]).round(3))
