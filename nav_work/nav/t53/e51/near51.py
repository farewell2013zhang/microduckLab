"""t51/near51.py: user rule (2026-12-20) 'too near: cannot tell'. ToF (8x8, 45 deg, t29/tof29.rec of the twin nav log tofz) cells with a hit
closer than D_NEAR are projected into the image with a camera aligned to the ToF axes (forward = centre beam, image down = world down
perpendicular to it; camera and ToF share the head, ~cm apart) -> each cell = square of half-size f*tan(45/16 deg) + margin.
near_mask(tag, f) -> half-res bool mask (or None when no ToF row)."""
import sys, math
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import numpy as np, cv2
import tof29 as TF, ref46 as M
TF.CACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/cache'
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/runs'
D_NEAR = 0.45; MARG = 6
_TF = {}


def tof(tag):
    if tag not in _TF: _TF[tag] = TF.rec(tag, RUNS)
    return _TF[tag]


def near_mask(tag, sim_t, dnear=None):
    dnear = D_NEAR if dnear is None else dnear
    Tf = tof(tag); k = TF.row_at(Tf, float(sim_t))
    if k < 0: return None
    m = np.zeros((640, 360), np.uint8)
    sel = (Tf['cls'][k] == 2) & (Tf['rng'][k] < dnear)
    if not sel.any(): return cv2.resize(m, (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    D = Tf['D'][k].astype(float); z = D.mean(0); z /= np.linalg.norm(z)
    dn = np.array([0, 0, -1.0]); y = dn - (dn @ z) * z; y /= max(np.linalg.norm(y), 1e-9); x = np.cross(y, z)
    Rc = np.stack([x, y, z], 1)
    u, v, zz, ok = TF.cells_px(Tf, k, Rc, Tf['O'][k], M.KF)
    h = int(M.KF[0, 0] * math.tan(math.radians(TF.FOV / 16))) + MARG
    for j in np.where(sel)[0]:
        # cells outside the image still cover the image near its border: clip the square
        uu, vv = int(round(u[j])), int(round(v[j]))
        if zz[j] <= 0.05: continue
        cv2.rectangle(m, (uu - h, vv - h), (uu + h, vv + h), 1, -1)
    return cv2.resize(m, (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0


if __name__ == '__main__':
    tag = sys.argv[1]; T = np.load(f'{M.N}/diag45/out/{tag}.pose45.npz'); Z = dict(T)
    for f in [int(a) for a in sys.argv[2:]]:
        nm = near_mask(tag, Z['sim_t'][f]); print(f, 'dist %.2f' % Z['dist'][f], 'near px', None if nm is None else int(nm.sum()))
