"""t11/app_g.py: design 055 T11 appearance cue A1 (Python reference; Rust: vision-rs/vcore/src/appear.rs, vpy.AppModel).

Problem (§41-§43): the lock slides from the target onto an adjacent object (floor, rug, wall, another box). Parallax cannot
separate them (the neighbour has parallax too). Appearance can: the locked thing should keep looking like itself.

Model (figure / ground colour, as human colour constancy uses chromaticity rather than brightness):
- a pixel's bin = 16 x 16 chromaticity (r/s, g/s with s = r+g+b, integer arithmetic) or one 'dark' bin (s < 60, chroma
  unreliable); sampled on the even-x / even-y grid (1/4 of the pixels).
- T = colour histogram of the target (tracker object mask), N = colour histogram of everything else in the picture,
  both running means (weight ALPHA, faster while young) updated on net frames while the lock is trusted: tracking,
  measured this net frame (misses 0), and the new mask itself not strongly against the model (mean LLR >= -TAU).
  A new lock (tracking starts or the lock path changes) restarts the model from that frame.
- LLR per bin L = log((T~ + e) / (N~ + e)) with T~, N~ the 3x3-smoothed chroma histograms, clipped to [-4, 4].
  Where target and rest look alike L ~ 0: the cue abstains by itself (unknown is not evidence).

Gate (before the tracker, on net frames, like the T9 F1 epi gate): every 8-connected net blob within the tracker's own
reach of the target (object-mask box + REACH_SIZES * half + REACH_PX + 2 |vel|) is scored by
  s = mean L over its sampled pixels     (appearance: target-like > 0, rest-like < 0)
  f = share of its sampled pixels inside the previous object mask carried by the camera step (or camera step + the
      target's velocity; the larger)  (where the target should be now)
and removed when s * (1 - f) < -TAU: a blob mostly where the target should be is kept whatever its colour (faces turn,
light changes); a blob beside it is removed only if it looks like the rest of the scene and not like the target.
Blobs with < 8 sampled pixels, and every blob while the model has < KMIN updates, are not judged.
Flag APP=llr:TAU (default off). Cost: one pass over 1/4 of the pixels per net frame for the bins + per-blob counts.
"""
import math
import numpy as np

NB = 257; DARK = 256; NC = 16; S_DARK = 60; EPS = 1e-3; LCLIP = 4.0; MINPX = 8
REACH_SIZES = 1.5; REACH_PX = 22.0


def bins(rgb):
    """rgb uint8 HxWx3 -> bin index on the even grid (H/2 x W/2, int32)."""
    a = rgb[::2, ::2].astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]; s = r + g + b
    sd = np.maximum(s, 1)
    rb = np.minimum(NC - 1, (NC * r) // sd); gb = np.minimum(NC - 1, (NC * g) // sd)
    return np.where(s < S_DARK, DARK, rb * NC + gb).astype(np.int32)


def car(h, x, y):
    """the point (x, y) carried by the 3x3 homography h (sums left to right, as vcore)"""
    x = float(x); y = float(y); w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    return ((h[0, 0] * x + h[0, 1] * y + h[0, 2]) / w, (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / w)


def smooth(p):
    """3x3 box over the 16x16 chroma plane (zero padded), the dark bin as is. Sums in the order dy, dx = -1..1."""
    c = p[:DARK].reshape(NC, NC); o = np.zeros((NC, NC))
    pad = np.zeros((NC + 2, NC + 2)); pad[1:-1, 1:-1] = c
    for dy in range(3):
        for dx in range(3):
            o = o + pad[dy:dy + NC, dx:dx + NC]
    return np.r_[(o / 9.0).ravel(), p[DARK]]


class App:
    def __init__(self, mode):
        a = mode.split(':'); assert a[0] == 'llr', mode
        self.tau = float(a[1])
        self.alpha = float(a[2]) if len(a) > 2 else 0.1
        self.kmin = int(a[3]) if len(a) > 3 else 3
        self.comp = len(a) > 4 and a[4] == 'c'   # A2: a target-like rival blob (s >= TAU) nearby cancels the position shield f
        # A3 (field 6 = G > 0): do not learn from a mask whose sampled area jumped above G x the running mean area of the
        # learned masks (the mask grew onto the floor / a neighbour: its colours must not enter the target model)
        self.grow = float(a[5]) if len(a) > 5 else 0.0
        self.reset(); self.last = None

    def reset(self):
        self.T = np.zeros(NB); self.N = np.zeros(NB); self.k = 0; self.L = None; self.area = 0.0

    def table(self):
        if self.L is None:
            a, b = smooth(self.T), smooth(self.N)
            self.L = np.array([min(LCLIP, max(-LCLIP, math.log((a[i] + EPS) / (b[i] + EPS)))) for i in range(NB)])
        return self.L

    def score_counts(self, cnt):
        """mean L of a bin-count vector (sum in bin order) or None"""
        n = int(cnt.sum())
        if n < MINPX: return None
        L = self.table(); s = 0.0
        for b in np.nonzero(cnt)[0]:
            s += float(cnt[b]) * float(L[b])
        return s / n

    def gate(self, mask, rgb, om_prev, cam_h, half, vel, warp):
        """mask (H x W u8 net mask), om_prev the tracker's object mask before this update (or None), cam_h the camera step
        (prev -> now), warp(m, H) = nearest-neighbour perspective warp (vpy.warp_nearest). -> (mask, blobs judged, removed)"""
        self.last = None
        if om_prev is None or self.k < self.kmin or not om_prev.any():
            return mask, 0, 0
        import cv2
        m = (mask > 0).astype(np.uint8)
        nl, lab = cv2.connectedComponents(m, connectivity=8)
        if nl <= 1: return mask, 0, 0
        Hh, W = m.shape
        ys, xs = np.nonzero(om_prev)
        r = REACH_SIZES * half + REACH_PX + 2 * math.hypot(vel[0], vel[1])
        # the reach box around the target carried by the camera (its box corners carried; the box of those)
        hc = np.asarray(cam_h, float).reshape(3, 3)
        cs = np.array([car(hc, x, y) for x, y in ((xs.min(), ys.min()), (xs.max(), ys.min()), (xs.min(), ys.max()), (xs.max(), ys.max()))])
        x0 = max(0, int(math.floor(min(cs[:, 0].min(), cs[:, 0].min() + vel[0]) - r))); x1 = min(W, int(math.ceil(max(cs[:, 0].max(), cs[:, 0].max() + vel[0]) + r)) + 1)
        y0 = max(0, int(math.floor(min(cs[:, 1].min(), cs[:, 1].min() + vel[1]) - r))); y1 = min(Hh, int(math.ceil(max(cs[:, 1].max(), cs[:, 1].max() + vel[1]) + r)) + 1)
        if x0 >= x1 or y0 >= y1: return mask, 0, 0
        near = np.unique(lab[y0:y1, x0:x1]); near = near[near > 0]
        if not len(near): return mask, 0, 0
        hv = hc.copy(); hv[0] = hc[0] + vel[0] * hc[2]; hv[1] = hc[1] + vel[1] * hc[2]
        c1 = warp(np.ascontiguousarray((om_prev > 0).astype(np.uint8)), np.ascontiguousarray(hc))[::2, ::2] > 0
        c2 = warp(np.ascontiguousarray((om_prev > 0).astype(np.uint8)), np.ascontiguousarray(hv))[::2, ::2] > 0
        bi = bins(rgb); ls = lab[::2, ::2]
        drop = []; info = []; sc = []
        for l in near:
            sel = ls == l
            cnt = np.bincount(bi[sel], minlength=NB)
            s = self.score_counts(cnt)
            if s is None: continue
            n = int(sel.sum()); f = max(int((sel & c1).sum()), int((sel & c2).sum())) / n
            sc.append((int(l), s, f, n))
        alt = self.comp and any(x[1] >= self.tau for x in sc)
        for l, s, f, n in sc:
            fe = 0.0 if (alt and s < 0) else f
            rm = s * (1.0 - fe) < -self.tau
            info.append((l, round(s, 3), round(f, 3), n, bool(rm)))
            if rm: drop.append(l)
        self.last = info
        if drop:
            mask = mask.copy(); mask[np.isin(lab, drop)] = 0
        return mask, len(info), len(drop)

    def learn(self, rgb, om, new_lock, measured):
        """after the tracker's update on a net frame. om = its object mask (None when not tracking)."""
        if om is None or not om.any():
            self.reset(); return 'reset'
        if new_lock:
            self.reset()
        bi = bins(rgb); sm = om[::2, ::2] > 0
        ct = np.bincount(bi[sm], minlength=NB).astype(float); cn = np.bincount(bi[~sm], minlength=NB).astype(float)
        if ct.sum() < MINPX or cn.sum() < MINPX: return 'small'
        if self.k >= self.kmin:
            if not measured: return 'unmeasured'
            s = self.score_counts(ct.astype(np.int64))
            if s is not None and s < -self.tau: return 'against'
            if self.grow > 0 and float(ct.sum()) > self.grow * self.area: return 'grown'
        a = max(self.alpha, 1.0 / (self.k + 1))
        self.area = (1 - a) * self.area + a * float(ct.sum())
        self.T = (1 - a) * self.T + a * (ct / ct.sum()); self.N = (1 - a) * self.N + a * (cn / cn.sum())
        self.k += 1; self.L = None
        return 'learn'
