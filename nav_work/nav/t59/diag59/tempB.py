"""t59/diag59/tempB.py TAG F...: is the user's temporal contradiction available? For each frame's output (object 1 track): spill px
(outside truth dil 3) -> (a) con53 per-px verdicts on the spill's textured px (con = contradicts static, cons = consistent with static over
all lags, rest untestable), same on the truth part; (b) con53.classify of the spill sub-region's own edges against the object's motion U
(as W1 would judge it if the spill were its own zone); (c) temporal: share of spill px that, mapped as STATIC background (rotation warp
from the pose) into frame f-1 and f+1, fall OUTSIDE that frame's output (= px that were / will be background there although they did not
move); and share of the true-mover part that maps (with the object shift from carry) inside the neighbour outputs."""
import sys, pickle, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR, con53 as CN
tag = sys.argv[1]; oi = int(sys.argv[2]); FS = [int(x) for x in sys.argv[3:]]
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
KF = np.array(json.load(open(f'{D}/vsim/K/{tag}.json'))['K'], float); KH = KF.copy(); KH[:2] /= 2; KH[0, 2] = (KF[0, 2] + .5) / 2 - .5; KH[1, 2] = (KF[1, 2] + .5) / 2 - .5
Zp = np.load(f'{D}/root/diag45/out/{tag}.pose45.npz')
def warp(m, f, g):
    Rk = Zp['Re'][g].T @ Zp['Re'][f]; Hm = KH @ Rk @ np.linalg.inv(KH)
    return cv2.warpPerspective(m.astype(np.uint8), Hm, (M.W, M.H), flags=cv2.INTER_NEAREST) > 0
o = R['res'][oi]; out = lambda f: o['track'][f] if (f in o['track'] and o['start'] <= f <= o['end']) else np.zeros((M.H, M.W), bool)
for f in FS:
    tm = LK.truth_half(S0, Z, f, R4); td = cv2.dilate(tm.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    m = out(f); sp = m & ~td; tp = m & td
    if f not in R['maps'] or 'roi' not in R['maps'][f]: continue
    mp = R['maps'][f]; Fr = R['F'][f]
    tex = mp['sel']
    s = f'f{f} out {int(m.sum())} spill {int(sp.sum())}: spill tested px {int((sp & tex).sum())} con {int((sp & mp["con"]).sum())} cons {int((sp & mp["cons"]).sum())} | truth part tested {int((tp & tex).sum())} con {int((tp & mp["con"]).sum())} cons {int((tp & mp["cons"]).sum())}'
    # CM for classify
    r = mp['roi']; fr = Fr['roi']; ii_f = np.full((M.H, M.W), -1); ii_f[fr['ys'], fr['xs']] = np.arange(len(fr['ys']))
    CM = dict(ys=r['ys'], xs=r['xs'], D=r['D'], tau=r['tau'], V=r['V'], e=r['e'], con=r['con'], cons=r['cons'],
              nx=fr['nx'][ii_f[r['ys'], r['xs']]].astype(np.float32), ny=fr['ny'][ii_f[r['ys'], r['xs']]].astype(np.float32))
    ii = np.full((M.H, M.W), -1, np.int32); ii[r['ys'], r['xs']] = np.arange(len(r['ys'])); CM['ii'] = ii
    if sp.sum() >= 20:
        U = CN._U_of(CM, m); K5 = np.ones((5, 5), np.uint8); K7 = np.ones((7, 7), np.uint8)
        own = (cv2.dilate(sp.astype(np.uint8), K5) > 0) & ~(cv2.dilate(tp.astype(np.uint8), K7) > 0) & ~CN.border_band()
        cl, ninf = CN.classify(CM, U, own); s += f' | classify(spill own edges) {cl} (inf {ninf}, own px {int((own & (ii >= 0)).sum())})'
        for g in (f - 1, f + 1):
            mg = out(g)
            if not mg.any(): s += f' | f{g}: no output'; continue
            w = warp(sp, f, g); s += f' | spill as static -> f{g}: outside its output {int((w & ~mg).sum())}/{int(w.sum())}'
    print(s)
