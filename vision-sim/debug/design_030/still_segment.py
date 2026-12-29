"""Design 030, still camera: the moving object's outline from the image sequence alone (past frames
only), no network. Truth is read only by score() for evaluation.

Per frame t:
  noise      sigma from the difference of this frame and the last (median, robust): the camera is still
  light      one global gain g_t: median ratio of this frame to the background memory over pixels the
             memory knows and that were background last frame (a pulsing lamp)
  background per pixel, the mean of the gain-normalised frames in which that pixel was judged background
             (count n_b): selective, so a stopped object is not learnt into the background
  change     per pixel, log LR 'not the background' (any colour: uniform over the RGB cube) vs 'the
             background' (Gaussian, variance sigma^2 (1 + 1/n_b) per channel); prior odds from last frame's
             share of changed pixels (Jeffreys +1/2). Pixels the memory does not know yet (never seen as
             background) are 'unknown'.
  layers     a changed pixel whose colour is the background's times one factor < 1 for all channels
             (shadow) or the background plus a non-negative amount (reflection) is a light layer, if
             that explains it better than 'any colour' (model comparison, one extra parameter)
  object     changed pixels that are not layers; the outline = the largest connected piece (one mover
             in these worlds), holes filled
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H_, W_ = 360, 640
LN_UNIF = -3 * math.log(256.0)  # any colour: uniform over the RGB cube, per pixel
LAYER_PIECES = True
RHO_MIN = 0.3  # darkest shadow factor allowed (measured 0.37 at the darkest, debug/design_029/effects.txt)
EXCLUDE_OBJ = True


class Still:
    """Background = per pixel the value seen most often so far (majority over the history): the mean of
    the frames that agreed with it (count n_b). A pixel also keeps its current stable run (frames in a row
    that agree with each other, mean and count n_r); when the run has lasted longer than the background
    has been seen (n_r > n_b), the run becomes the background. A place an object left (seen as background
    only while the object stood there) is relearnt at once; a floor seen for long under an object that
    stops is kept until the object has stood there longer than the floor was seen - no threshold."""

    def __init__(self):
        self.B = None
        self.nb = np.zeros((H_, W_))
        self.R = None
        self.nr = np.zeros((H_, W_))
        self.prev = None
        self.changed_share = 0.5
        self.obj_last = np.zeros((H_, W_), bool)
        self.bg_last = np.ones((H_, W_), bool)

    def _agree(self, I, M, n, var):
        """log LR 'I is the value M (mean of n)' vs 'any colour', per pixel."""
        v = var * (1 + 1 / np.maximum(n, 1))
        d2 = ((I - M) ** 2).sum(2)
        return -d2 / (2 * v) - 1.5 * np.log(2 * math.pi * v) - LN_UNIF

    def _layer_bf(self, I, Bg, piece, var):
        """log BF layer vs opaque for a piece, on fine detail: layer -> I's fine detail = Bg's fine detail
        (scaled by the layer's local factor ~ 1 for an added field, rho for a shadow: one gain fitted);
        opaque -> I's fine detail is its own, of unknown size (its measured variance, one parameter). Independent samples ~ per pixel (pixel noise is independent in the sim)."""
        ys, xs = np.nonzero(piece)
        if len(xs) < 20:
            return None
        y0, y1, x0, x1 = max(ys.min() - 6, 0), min(ys.max() + 7, H_), max(xs.min() - 6, 0), min(xs.max() + 7, W_)
        hp = lambda A: A - cv2.GaussianBlur(A, (0, 0), 2.0)
        Ii = hp(I[y0:y1, x0:x1].mean(2))
        Bi = hp(Bg[y0:y1, x0:x1].mean(2))
        m = piece[y0:y1, x0:x1]
        a_, b_ = Ii[m], Bi[m]
        gain = float((a_ * b_).sum() / max((b_ * b_).sum(), 1e-6))
        # a layer leaves the floor's texture at nearly full strength: a reflection adds (gain 1), a shadow
        # darkens by the share of light it takes away (measured 0.37-0.56 in these worlds): gain in
        # [RHO_MIN, 1]. An opaque thing hides it (gain 0).
        gain = min(max(gain, RHO_MIN), 1.0)
        n = len(a_)
        # Does the background's fine texture appear in the piece? Both models give the piece fine detail of
        # its own (a reflection carries the mirrored object's detail too), of unknown size; the layer model
        # adds the background's texture times a gain. log BF = the drop in residual variance the
        # background term buys, minus its one parameter. An opaque thing hides the texture: gain ~ 0.
        s_a = max(float((a_ ** 2).mean()), 1e-9)
        s_r = max(float(((a_ - gain * b_) ** 2).mean()), 1e-9)
        ll_layer = -0.5 * n * (1 + math.log(2 * math.pi * s_r)) - 0.5 * 2 * math.log(n)
        ll_opaque = -0.5 * n * (1 + math.log(2 * math.pi * s_a)) - 0.5 * 1 * math.log(n)
        return ll_layer - ll_opaque

    def step(self, img):
        I = img.astype(np.float64)
        empty = np.zeros((H_, W_), bool)
        if self.prev is None:
            self.prev, self.B, self.R = I, I.copy(), I.copy()
            self.nb[:] = 1
            self.nr[:] = 1
            return dict(obj=empty, change=empty, layer=empty, moving=empty)
        sigma = float(np.median(np.abs(I - self.prev))) / 0.6745 / math.sqrt(2)
        var = sigma ** 2
        ref = self.bg_last & (self.B.mean(2) > 5)
        g = float(np.median(I[ref].mean(1) / self.B[ref].mean(1))) if ref.sum() > 1000 else 1.0
        Bg = g * self.B
        prior = math.log(self.changed_share / (1 - self.changed_share))
        llr = -self._agree(I, Bg, self.nb, var) + prior
        change = llr > 0
        # moving now: this frame disagrees with the last (same light gain between the two)
        # (two noisy frames: variance 2 sigma^2 per channel)
        g_pp = float(np.median(I[ref].mean(1) / np.maximum(self.prev[ref].mean(1), 1e-6))) if ref.sum() > 1000 else 1.0
        moving = (-self._agree(I, self.prev * g_pp, 1e9, 2 * var) + prior) > 0
        # light layers among the changed pixels
        bb = (Bg ** 2).sum(2)
        rho = np.clip((I * Bg).sum(2) / np.maximum(bb, 1e-6), 0, 1)
        r_sh = ((I - rho[..., None] * Bg) ** 2).sum(2)
        a = np.clip((I - Bg).mean(2), 0, None)
        r_rf = ((I - Bg - a[..., None]) ** 2).sum(2)
        vv = var * (1 + 1 / np.maximum(self.nb, 1))
        ll_layer = -np.minimum(r_sh, r_rf) / (2 * vv) - 1.5 * np.log(2 * math.pi * vv) - 0.5 * math.log(3) - math.log(2)
        layer = change & (ll_layer > LN_UNIF)
        obj_px = change & ~layer
        k, lab, stats, _ = cv2.connectedComponentsWithStats(obj_px.astype(np.uint8), connectivity=8)
        obj = empty.copy()
        layer_pieces = empty.copy()
        if k > 1:
            # a piece is a light layer (reflection: background + a smooth added field; shadow: background
            # times a smooth factor) if the background's own fine texture shows through it; an opaque
            # thing hides it. Compared on the fine (high-pass) part only, model comparison per piece.
            for c in range(1, k):
                if stats[c, cv2.CC_STAT_AREA] < 20:
                    continue
                bf = self._layer_bf(I, Bg, lab == c, var) if LAYER_PIECES else None
                if bf is not None and bf > 0:
                    layer_pieces |= lab == c
            obj_px = obj_px & ~layer_pieces
            lab = np.where(layer_pieces, 0, lab)
            mv = np.bincount(lab[moving & obj_px], minlength=k)[1:]
            ov = np.bincount(lab[self.obj_last & obj_px], minlength=k)[1:]
            if mv.max() > 0:
                pick = 1 + int(np.argmax(mv))  # the piece that moves now
            elif ov.max() > 0:
                pick = 1 + int(np.argmax(ov))  # stopped: the piece where the object was
            else:
                pick = 0
            if pick:
                obj = lab == pick
                ff = obj.astype(np.uint8).copy()
                cv2.floodFill(ff, np.zeros((H_ + 2, W_ + 2), np.uint8), (0, 0), 1)
                obj |= ff == 0
        # memory: background where it agrees; stable runs; a run older than the background replaces it
        bgnow = ~change & (~obj if EXCLUDE_OBJ else True)  # the object's pixels never teach the background
        self.B[bgnow] = (self.B[bgnow] * self.nb[bgnow, None] + I[bgnow] / g) / (self.nb[bgnow, None] + 1)
        self.nb[bgnow] += 1
        same = self._agree(I / g, self.R, self.nr, var) > 0
        self.R[same] = (self.R[same] * self.nr[same, None] + I[same] / g) / (self.nr[same, None] + 1)
        self.nr[same] += 1
        self.R[~same] = I[~same] / g
        self.nr[~same] = 1
        swap = change & (~obj if EXCLUDE_OBJ else True) & (self.nr > self.nb)
        self.B[swap] = self.R[swap]
        self.nb[swap] = self.nr[swap]
        self.bg_last = bgnow | swap
        self.changed_share = (change.sum() + 0.5) / (change.size + 1)
        self.prev = I
        self.obj_last = obj
        return dict(obj=obj, change=change, layer=layer | layer_pieces, moving=moving, sigma=sigma, gain=g)


def score(d, k, obj):
    tg = int(d['target_geom'])
    truth = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
    if truth.sum() < 50:
        return None
    cover = (obj & truth).sum() / truth.sum()
    extra = (obj & ~truth).sum() / max(1, obj.sum())
    return cover, extra


def run(world, seed, video=None):
    d = np.load(ROOT / f'data/seq030/{world}_s{seed}.npz')
    st = Still()
    rows = []
    writer = None
    for k in range(d['noisy'].shape[0]):
        r = st.step(d['noisy'][k])
        sc = score(d, k, r['obj'])
        rows.append((k, sc))
        if video:
            img = cv2.cvtColor(d['noisy'][k], cv2.COLOR_RGB2BGR).copy()
            o = img.copy()
            o[r['layer']] = (128, 128, 128)
            o[r['obj']] = (255, 255, 0)
            img = cv2.addWeighted(o, 0.5, img, 0.5, 0)
            tg = int(d['target_geom'])
            truth = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
            cs, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
            txt = f'{world} f{k}' + ('' if sc is None else f'  cover {sc[0]:.2f} extra {sc[1]:.2f}')
            cv2.putText(img, txt, (6, 18), 0, 0.5, (255, 255, 255), 1)
            if writer is None:
                writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*'avc1'), 15, (W_, H_))
            writer.write(img)
    if writer:
        writer.release()
    return rows


def summary(world, rows):
    vis = [sc for _, sc in rows if sc is not None]
    ok = sum(1 for c, e in vis if c >= 0.9 and e <= 0.1)
    bad = [(k, round(sc[0], 2), round(sc[1], 2)) for k, sc in rows if sc is not None and not (sc[0] >= 0.9 and sc[1] <= 0.1)]
    return f'{world:22s} visible {len(vis):3d}  cover>=0.9&extra<=0.1: {ok:3d}  ({100 * ok / max(len(vis), 1):.0f}%)  worst: {sorted(bad, key=lambda t: t[1] - t[2])[:4]}'


if __name__ == '__main__':
    RUNS = [('carpet_rolling', 300), ('pulsing_light_circle', 300), ('stop_and_go', 300), ('wood_fast', 300),
            ('wood_circle', 300), ('tile_approach', 301), ('walker_on_wood', 300), ('plain_crossing', 300),
            ('tile_fast', 301), ('pulsing_light_wood', 300)]
    for w, s in RUNS:
        print(summary(w, run(w, s)), flush=True)
