"""t55/probe55.py NAME TAG A B: phase-1 tolerance probe (design 055 §101). Per reference frame r in [A, B]: T53n frozen config (t53c eval53
FROZEN, CHAIN=3), F from core55.frame_rel55 (D/FM/om asserted identical to core51.frame_rel on the first frame), then con53.maps with
  n  = T53n tolerance (|fl| after the sensor prewarp),
  i  = T55 'img'  (|fl - RF(om)| + rotation-fit covariance),
  f  = T55 'fit2' (|fl - R2| with R2 = robust 2D rotation fit of the prewarped flow + its covariance).
Truth mover px (CM textured px inside the truth mask), static ring 2-15 px around it, rest of the frame (> 15 px from truth).
Per px: tol = 3 tau (median over valid lags), U_k = mover image motion per lag (fit_U on the mover px, T53n weights, common to all modes),
informative = >= 3 valid lags with |n.U_k| >= max(3 tau, DMIN) (as T53p OINF), contradicting = con53 'con'.
Output: out/probe_NAME.jsonl (one line per frame), logs/probe_NAME.log."""
import sys, os, json, time, shutil, importlib.util
Nn = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{Nn}/t55'
sys.path[:0] = [f'{Nn}/seg44', f'{Nn}/t53/e51', f'{Nn}/t53c']
import numpy as np, cv2
spec = importlib.util.spec_from_file_location('eval53c', f'{Nn}/t53c/eval53.py'); EV = importlib.util.module_from_spec(spec); spec.loader.exec_module(EV)
SG, K, M, C = EV.SG, EV.K, EV.M, EV.C
assert K.__file__.startswith(f'{Nn}/t53c') and SG.__file__.startswith(f'{Nn}/t53c'), (K.__file__, SG.__file__)
SG.PS3['CEXT'] = 0
sys.path.insert(0, D)
import core55 as X
import lk51 as LK, render44 as R4
X.DIAG = True
name, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(f'{D}/out', exist_ok=True); os.makedirs(f'{D}/logs', exist_ok=True)
cd = f'{D}/dev/prb_{name}'; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
clip = M.Clip(tag); Z = clip.Z; Sg = dict(np.load(f'{Nn}/t53/seg/{tag}.seg44.npz'))
K5 = np.ones((5, 5), np.uint8); K31 = np.ones((31, 31), np.uint8)
fo = open(f'{D}/out/probe_{name}.jsonl', 'w'); lg = open(f'{D}/logs/probe_{name}.log', 'w')
orig_maps = X._orig['maps']; t0 = time.time(); checked = False


def pxstats(CM, idx, U):
    if len(idx) == 0: return dict(n=0)
    tau = CM['tau'][:, idx].astype(np.float32); Vp = CM['V'][:, idx]
    tol = np.where(Vp, 3 * tau, np.nan); ptol = np.nanmedian(np.where(Vp.any(0)[None], tol, 0), 0)
    r = dict(n=int(len(idx)), con=int(CM['con'][idx].sum()), tol=ptol.astype(np.float32))
    if U is not None:
        Uk = np.nan_to_num(U); pred = Uk[:, 0:1] * CM['nx'][idx][None] + Uk[:, 1:2] * CM['ny'][idx][None]
        inf = Vp & np.isfinite(U[:, :1]) & (np.abs(pred) >= np.maximum(3 * tau, K.CP['DMIN']))
        isinf = inf.sum(0) >= 3
        r.update(inf=int(isinf.sum()), infcon=int((isinf | CM['con'][idx]).sum()), unU=np.median(np.abs(pred)[Vp]) if Vp.any() else 0.0)
    return r


for r in range(a, b + 1):
    t1 = time.time()
    Rw = C.raw(clip, r, cd, True)
    F = X.frame_rel55(clip, r, Rw, cd)
    if not checked:
        Fo = X._orig['frame_rel'](clip, r, Rw, cd)
        for kk in ('D', 'FM', 'V', 'S', 'om'): assert np.array_equal(Fo[kk], F[kk]), f'frame_rel55 differs in {kk}'
        print('identity check frame_rel55 == core51.frame_rel on D FM V S om: OK', file=lg, flush=True); checked = True; del Fo
    M.fit_pixels(F)
    CMs = {'n': orig_maps(clip, F)}
    for md, key in (('i', 'FM55i'), ('f', 'FM55f')):
        F2 = dict(F); F2['FM'] = F[key]; CMs[md] = orig_maps(clip, F2)
    tmh = LK.truth_half(Sg, Z, r, R4) if Z['npx'][r] > 0 else np.zeros((M.H, M.W), bool)
    npx = int(Z['npx'][r]); sp = float(Z['tspeed'][r]); spin = bool(EV.spin_only(Z, r)) if npx >= 40 else False
    mov = npx >= 40 and (sp > 0.1 or spin)
    CMn = CMs['n']; ys, xs = CMn['ys'], CMn['xs']
    d2 = cv2.dilate(tmh.astype(np.uint8), K5) > 0; d15 = cv2.dilate(tmh.astype(np.uint8), K31) > 0
    im = np.nonzero(tmh[ys, xs])[0]; ir = np.nonzero(d15[ys, xs] & ~d2[ys, xs])[0]; ia = np.nonzero(~d15[ys, xs])[0]
    U = K.fit_U(CMn, im) if (mov and len(im) >= 6) else None
    rec = dict(tag=tag, f=r, npx=npx, sp=round(sp, 3), spin=spin, mov=bool(mov), yawr=float(Z['yawr'][r]), npix=int(len(ys)),
               sigrot_med=[round(float(x), 3) for x in F['sigrot_med']])
    # decomposition of the |flow| term on mover / ring px (median over valid lags x px)
    for nm, idx in (('m', im), ('r', ir), ('a', ia)):
        if len(idx) == 0: continue
        Vp = F['V'][:, ys[idx], xs[idx]]
        for kk in ('FM', 'FM55i', 'FM55f', 'RFmag', 'R2mag'):
            v = F[kk][:, ys[idx], xs[idx]][Vp]; rec[f'{nm}_{kk}'] = round(float(np.median(v)), 2) if v.size else None
        # tau terms (T53n): sig_k, REL |fl|, KAP x parallax (from tau^2 - sig^2 - REL^2 FM^2)
        if Vp.any():
            t2 = CMn['tau'][:, idx].astype(np.float32) ** 2; sg2 = np.asarray(F['sig'], np.float32)[:, None] ** 2 + 0 * t2
            rl2 = (M.P['REL'] * F['FM'][:, ys[idx], xs[idx]]) ** 2
            rec[f'{nm}_terms'] = [round(float(np.median(np.sqrt(x[Vp]))), 2) for x in (sg2, rl2, np.maximum(t2 - sg2 - rl2, 0))]
    for md, CM in CMs.items():
        for nm, idx in (('m', im), ('r', ir), ('a', ia)):
            st = pxstats(CM, idx, U if nm == 'm' else None)
            tol = st.pop('tol', None)
            rec[f'{md}_{nm}'] = {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()}
            if tol is not None and len(tol): rec[f'{md}_{nm}']['tolmed'] = round(float(np.median(tol)), 2); rec[f'{md}_{nm}']['tolq'] = np.round(np.percentile(tol, [25, 75]), 2).tolist()
    rec['ms'] = int(1000 * (time.time() - t1))
    fo.write(json.dumps(rec) + '\n'); fo.flush()
    print(r, rec['ms'], 'ms', 'mov' if mov else '-', {md: rec.get(f'{md}_m') for md in CMs}, file=lg, flush=True)
print(f'DONE {name} {tag} {a}-{b} {time.time() - t0:.0f} s', file=lg, flush=True)
shutil.rmtree(cd, ignore_errors=True)
