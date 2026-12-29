"""t59/diag59/occA.py TAG F...: (1) colour zones (ref47.zones) on the truth: zone count / sizes / edge-px fraction; (2) occlusion evidence
the pipeline discards: invalid matches (photometric or out of image -> V False) of textured px in a band 2..8 px outside the truth, per lag,
split into the side the mover moves TO (leading, by the truth centroid motion in the rotation-compensated image) and the opposite side,
vs the invalid rate of all textured px of the frame; and the parallax bound for the floor next to the mover."""
import sys, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR, json
tag = sys.argv[1]; FS = [int(x) for x in sys.argv[2:]]
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
KF = np.array(json.load(open(f'{D}/vsim/K/{tag}.json'))['K'], float); KH = KF.copy(); KH[:2] /= 2; KH[0, 2] = (KF[0, 2] + .5) / 2 - .5; KH[1, 2] = (KF[1, 2] + .5) / 2 - .5
Zp = np.load(f'{D}/root/diag45/out/{tag}.pose45.npz')
def tmask(f): return LK.truth_half(S0, Z, f, R4)
for f in FS:
    tm = tmask(f); Fr = R['F'][f]; lab = R['lab'].get(f)
    zz, cc = np.unique(lab[tm], return_counts=True)
    print(f'=== f{f} truth {tm.sum()} px: colour-edge px (label 0) {int(cc[zz == 0].sum()) if (zz == 0).any() else 0}, zones {[(int(z), int(c), int((lab == z).sum())) for z, c in zip(zz, cc) if z > 0]} (zone, px on truth, zone size)')
    r = Fr['roi']; lag = Fr['lag']; img = np.zeros((M.H, M.W), np.int32) - 1; img[r['ys'], r['xs']] = np.arange(len(r['ys']))
    tex = Fr['tex']; band = (cv2.dilate(tm.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & tex
    ys, xs = np.nonzero(tm); c0 = np.array([xs.mean(), ys.mean()])
    by, bx = np.nonzero(band); ib = img[by, bx]; Vb = r['V'][:, ib]
    allt = img[tex]; Va = r['V'][:, allt]
    rows = []
    for j, L in enumerate(lag):
        k = f + int(L)
        tk = tmask(k)
        if not tk.any(): continue
        # truth centroid of frame k mapped into frame f's rotation-compensated coords (rotation only)
        Rk = Zp['Re'][k].T @ Zp['Re'][f]; Hm = KH @ Rk @ np.linalg.inv(KH); yk, xk = np.nonzero(tk)
        q = np.linalg.inv(Hm) @ np.array([xk.mean(), yk.mean(), 1.0]); ck = q[:2] / q[2]; u = ck - c0
        if np.hypot(*u) < 0.5: lead = np.zeros(len(bx), bool)
        else: lead = ((bx - c0[0]) * u[0] + (by - c0[1]) * u[1]) > 0
        inv = ~Vb[j]
        rows.append((int(L), round(float(np.hypot(*u)), 1), int((inv & lead).sum()), int(lead.sum()), int((inv & ~lead).sum()), int((~lead).sum()), round(float((~Va[j]).mean()), 3)))
    print('   lag, mover shift px (rot-comp), invalid lead/lead, invalid trail/trail, frame invalid rate:')
    for x in rows: print('   ', x)
