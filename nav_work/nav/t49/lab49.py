"""t49/lab49.py: check of the truth still/moving label around the 3 T48 still videos (truth19 position/speed vs mask image motion)"""
import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, render44 as R4
N = M.N
for tag, a, b in (('t42v_l_s217', 8836, 8852), ('t42v_l_s218', 6818, 6846), ('t42v_l_s233', 6830, 6850)):
    Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); T = Z['sim_t']; clip = M.Clip(tag); S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
    mx, my = Z['mx'], Z['my']
    print(f'== {tag} frames {a}-{b}: f t speed | pos step mm (0 = stale read) | speed over +-0.3 s | mask px | mask motion px/frame (rotation-warped centroid, IoU)')
    prev = None
    for f in range(a, b + 1):
        st = 1000 * np.hypot(mx[f] - mx[f - 1], my[f] - my[f - 1])
        i0 = int(np.searchsorted(T, T[f] - 0.3)); i1 = min(len(T) - 1, int(np.searchsorted(T, T[f] + 0.3)))
        ss = np.hypot(mx[i1] - mx[i0], my[i1] - my[i0]) / max(T[i1] - T[i0], 1e-3)
        m = R4.mask_of(S, f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
        m = cv2.resize(m.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST)
        mm = ''
        if prev is not None and m.sum() and prev.sum():
            Hm = M.KH @ clip.rel(f - 1, f)[0] @ np.linalg.inv(M.KH)
            pw = cv2.warpPerspective(prev, Hm, (M.W, M.H), flags=cv2.INTER_NEAREST)
            if pw.sum():
                y0, x0 = np.argwhere(pw).mean(0); y1, x1 = np.argwhere(m).mean(0)
                mm = f'{np.hypot(x1 - x0, y1 - y0):.1f} IoU {((pw > 0) & (m > 0)).sum() / max(((pw > 0) | (m > 0)).sum(), 1):.2f}'
        print(f'{f} {T[f]:.2f} {Z["speed"][f]:.2f} | {st:.0f} | {ss:.2f} | {int(m.sum())} | {mm}')
        prev = m
