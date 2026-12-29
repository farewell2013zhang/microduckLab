"""t61e/mir61e.py: MIRROR reflection class (T61e item 3; rule fixed 2026-12-27 BEFORE any re-scoring; examples named by the user:
vs59seq_tile_fast_s301 f63 / 100-103 ball reflection, vs59hld_walker_on_tile_s303 f120 red box reflection). On a glossy floor the mirror image
of a mover lies straight below it, further below than its contact point / shadow when the mover is above the floor (at about twice its
height above the floor), and carries the mover's colour blended into the floor colour. A false region / spill blob that is neither a refl59
reflection nor an own shadow (osh) counts as the mover's own reflection (lowest class, counted with osh, also separately as 'mir') if for
some truth mover component b (>= 10 half px):
  (1) below:   region top > b bottom and region top - b bottom <= max(10 b.h, 80) half px;
  (2) aligned: >= 60 % of its columns within [b.x0 - max(4, 0.5 b.w), b.x1 + max(4, 0.5 b.w)], width <= 1.6 b.w + 4, height <= 2 b.h + 4;
  (3) chroma:  (v2, see below) with ab_m = mean a*b* of the mover's px, ab_f = mean a*b* of the ring 3..8 px around the region (outside every
               truth mover and the region): |ab_m - ab_f| >= 10; the region's px whose chroma distance from ab_f is at least the region median
               (its reflection-coloured half) have a mean chroma shift s = ab - ab_f with |s| >= 3, |s| <= 1.2 |ab_m - ab_f| and
               cos(s, ab_m - ab_f) >= 0.8 (the reflection adds the mover's hue; lightness is ignored: a specular reflection can be brighter
               than the floor, a mirror image of a dark object darker).
  v1 (blend in full Lab, alpha in [0.15, 1.2]) was replaced on the named examples only, before any set was re-scored: the ball's reflection
  at f100-103 is BRIGHTER and bluish on the light tile (additive specular light), so a Lab blend towards the dark blue ball fails (alpha 0).
Untestable (no ring / mover colour equal to the floor) -> not a reflection (stays false / spill)."""
import numpy as np, cv2
def _lab(img): return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)
def comps(t):
    n, lab, st, cen = cv2.connectedComponentsWithStats(t.astype(np.uint8), 8); out = []
    for i in range(1, n):
        if st[i, 4] < 10: continue
        x, y, w, h = st[i, :4]; out.append(dict(m=lab == i, x0=x, x1=x + w - 1, y0=y, y1=y + h - 1, w=w, h=h))
    return out
def ismirror(m, img, tmh):
    ys, xs = np.nonzero(m)
    if not len(xs) or img is None: return False
    L = None
    for b in comps(tmh):
        if not (ys.min() > b['y1'] and ys.min() - b['y1'] <= max(10 * b['h'], 80)): continue
        tol = max(4, 0.5 * b['w']); cols = np.unique(xs)
        if ((cols >= b['x0'] - tol) & (cols <= b['x1'] + tol)).mean() < 0.6: continue
        if cols.max() - cols.min() + 1 > 1.6 * b['w'] + 4 or ys.max() - ys.min() + 1 > 2 * b['h'] + 4: continue
        if L is None: L = _lab(img)
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~tmh
        if ring.sum() < 10: continue
        abm, abf = L[b['m']][:, 1:].mean(0), L[ring][:, 1:].mean(0); dm = abm - abf; nd = float(np.linalg.norm(dm))
        if nd < 10: continue
        ab = L[m][:, 1:] - abf; dd = np.linalg.norm(ab, axis=1); sh = ab[dd >= np.median(dd)].mean(0); ns = float(np.linalg.norm(sh))
        if 3 <= ns <= 1.2 * nd and float(sh @ dm) / (ns * nd) >= 0.8: return True
    return False
