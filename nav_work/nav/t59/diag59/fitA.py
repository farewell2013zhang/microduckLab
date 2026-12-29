"""t59/diag59/fitA.py TAG F...: re-computes ref46.fit_pixels on the stored truth-px series (D, S, V, FM, sig) of the given frames and
compares variants: as coded (free rhythm gain a, any sign), a fixed 0, a >= 0; reports corr(S, tau) on the truth px (collinearity of the
rhythm regressor with own motion), the misfit scale, and the robot/camera motion (pose 'e' translation and rotation over +-30 frames)."""
import sys, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR
tag = sys.argv[1]; FS = [int(x) for x in sys.argv[2:]]
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
Zp = np.load(f'{D}/root/diag45/out/{tag}.pose45.npz')
P = M.P
for f in FS:
    Fr = R['F'][f]; r = Fr['roi']; tm = LK.truth_half(S0, Z, f, R4); td = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inr = td[r['ys'], r['xs']] & Fr['tex'][r['ys'], r['xs']]
    Dd = r['D'][:, inr].astype(np.float32); Ss = r['S'][:, inr].astype(np.float32); V = r['V'][:, inr]; FM = r['FM'][:, inr].astype(np.float32)
    lag = Fr['lag']; tau = Fr['tau']; sig = Fr['sig']
    Rr, Cr = Zp['Re'][f], Zp['Ce'][f]
    mv = []
    for L in (-30, -16, 16, 30):
        k = f + L
        if 0 <= k < len(Zp['Re']):
            Rk = Zp['Re'][k]; ang = np.degrees(np.arccos(np.clip((np.trace(Rk.T @ Rr) - 1) / 2, -1, 1))); mv.append((L, round(float(np.linalg.norm(Zp['Ce'][k] - Cr)), 3), round(float(ang), 1)))
    print(f'=== f{f} truth tex px {inr.sum()}  camera (lag, |dC| m, rot deg): {mv}')
    for (lo, hi) in P['WINS']:
        js = [j for j in range(len(lag)) if lo <= lag[j] <= hi]
        w = V[js] / ((sig[js] ** 2)[:, None] + (P['REL'] * FM[js]) ** 2); t = tau[js][:, None] * np.ones_like(Dd[js]); s = Ss[js]; d = Dd[js]
        res = {}
        for mode in ('free', 'a0', 'apos'):
            Sss = (w * s * s).sum(0); Sst = (w * s * t).sum(0); Stt = (w * t * t).sum(0); Sds = (w * d * s).sum(0); Sdt = (w * d * t).sum(0)
            reg = 1e-3 * Sss + 1e-9; Sss2 = Sss + reg; det = Sss2 * Stt - Sst ** 2
            b = (Sss2 * Sdt - Sst * Sds) / np.maximum(det, 1e-12); a = (Stt * Sds - Sst * Sdt) / np.maximum(det, 1e-12); varb = Sss2 / np.maximum(det, 1e-12)
            if mode == 'a0' or (mode == 'apos'):
                b0 = Sdt / np.maximum(Stt, 1e-12); v0 = 1 / np.maximum(Stt, 1e-12)
                use = np.ones_like(a, bool) if mode == 'a0' else a < 0
                b = np.where(use, b0, b); varb = np.where(use, v0, varb); a = np.where(use, 0, a)
            rr = d - a * s - b * t; chi = (w * rr * rr).sum(0); nv = V[js].sum(0); scale = np.sqrt(np.maximum(chi / np.maximum(nv - 2, 1), 1.0))
            z = np.abs(b) / np.maximum(np.sqrt(varb) * scale, 1e-6); g = np.abs(b) * np.max(np.abs(tau[js]))
            ok = (nv >= max(4, len(js) // 2)); z = np.where(ok & (g >= P['D0']), z, 0)
            res[mode] = (int((z >= P['Z0']).sum()), float(np.median(z)), float(np.median(scale)), float(np.mean(a < 0)))
        cc = np.array([np.corrcoef(Ss[js][:, i], tau[js])[0, 1] if V[js][:, i].sum() >= 4 and Ss[js][:, i].std() > 1e-6 else np.nan for i in range(Dd.shape[1])])
        print(f'  win {lo:>4},{hi:>3}: px z>=5 / med z / med misfit scale / frac a<0 : free {res["free"][0]:3d} {res["free"][1]:.1f} {res["free"][2]:.2f} {res["free"][3]:.2f} | a=0 {res["a0"][0]:3d} {res["a0"][1]:.1f} {res["a0"][2]:.2f} | a>=0 {res["apos"][0]:3d} {res["apos"][1]:.1f} | med |corr(S,tau)| {np.nanmedian(np.abs(cc)):.2f}  med|S| {np.median(np.abs(s)):.2f} med|D| {np.median(np.abs(d[V[js]])):.2f} sig {np.round(sig[js],2).tolist()}')
