"""t51/rugq/boxlag.py: per lag, box outline edges vs background edges: valid share and |normal displacement| / noise (after rotation)."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, core51 as C, eval51 as E, render44 as R4, lk51 as LK
tag = 't42v_l_s233'; clip = M.Clip(tag); Z = clip.Z; H, W = 320, 180
S = E.truth_npz(tag) if hasattr(E, 'truth_npz') else dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
K9 = np.ones((9, 9), np.uint8)
for f in [int(a) for a in sys.argv[1:]]:
    F = C.build_F(clip, f, None, store=False)
    tm = LK.truth_half(S, Z, f, R4).astype(bool); d9 = cv2.dilate(tm.astype(np.uint8), K9) > 0
    ob = (cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & F['tex']
    yy, xx = np.mgrid[:H, :W]; ob &= (xx < W - 4) & (xx > 3) & (yy > 3) & (yy < H - 4)
    bg = F['tex'] & ~(cv2.dilate(tm.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    print(f"f{f} box {tm.sum()}px yaw {Z['yawr'][f]:.0f} deg/s speed {Z['tspeed'][f]:.2f} | box outline edge px {ob.sum()}")
    print("   lag   valid(box/bg)   median|d|/sig box   bg   | share of box outline px with |d|>3sig")
    for j, L in enumerate(F['lag']):
        vb = F['V'][j][ob]; vg = F['V'][j][bg]
        db = np.abs(F['D'][j][ob][vb]) / F['sig'][j]; dg = np.abs(F['D'][j][bg][vg]) / F['sig'][j]
        print(f"   {int(L):4d}   {vb.mean():.2f}/{vg.mean():.2f}        {np.median(db) if len(db) else -1:6.1f}       {np.median(dg) if len(dg) else -1:5.1f}  | {(db > 3).sum() / max(ob.sum(), 1):.2f}")
    sys.stdout.flush()
