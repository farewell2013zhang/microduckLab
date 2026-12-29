"""t23/prior23.py: design 055 T23 temporal persistence - shared helpers.
Prior channel (input 10, last): the previous NET frame's calibrated p(moving) (class weights divided out, = TR.corrected[:, 1]) at the
net's size, carried into the current frame by the composed floor-plane homographies of the camera steps since then (the same
K (R + t n^T / h) K^-1 the net uses for the frame before, MN.carried); zero at the first net frame, after a gap, or when unknown.
The net runs every 2nd camera frame (h2), so the prior is 2 camera frames old.
Labels (sim truth, soft decay): a mover counts as moving while its 3D speed >= V_MOVE (0.025 m/s) or it deforms (walker);
after it slows below that, its target probability q = 0.5 ** (t_still / 3 s) (q = 0.5 at 3 s: the calibrated argmax flips there),
q = 0 after 6 s; a mover that never moved has q = 0. Soft target: q on 'moving', 1 - q on 'still thing'."""
import numpy as np, cv2

V_MOVE, HALF_LIFE, Q_CUT = 0.025, 3.0, 6.0
H, W = 160, 90


def mover_q(mpos, walker, fps):
    """mpos (n, 2, 3) mover centres (nan absent), walker (2,) -> q (n, 2), t_still (n, 2) seconds (inf = never moved), speed (n, 2)."""
    n = len(mpos)
    sp = np.zeros((n, 2)); sp[1:] = np.linalg.norm(np.diff(mpos, axis=0), axis=2) * fps
    sp = np.nan_to_num(sp, nan=0.0)
    q = np.zeros((n, 2)); ts = np.full((n, 2), np.inf)
    for k in range(2):
        last = None
        for f in range(n):
            if np.isnan(mpos[f, k, 0]): continue
            if walker[k] or sp[f, k] >= V_MOVE: last = f
            if last is not None:
                ts[f, k] = (f - last) / fps
                q[f, k] = 0.5 ** (ts[f, k] / HALF_LIFE) if ts[f, k] <= Q_CUT else 0.0
    return q, ts, sp


def inst_net(inst_half, cls_net):
    """inst at half size (320x180) -> net size (160x90): the 2x2 block's mover id where the net-size class is 1."""
    h, w = inst_half.shape
    b = inst_half.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
    o = np.where((b == 1).sum(-1) >= (b == 2).sum(-1), 1, 2).astype(np.uint8)
    o[(b == 0).all(-1)] = 0
    o[cls_net != 1] = 0
    return o


def hom(rel, step, normal_prev, height_prev, K):
    return K @ (np.asarray(rel, np.float64) + np.outer(step, normal_prev) / max(float(height_prev), 1e-6)) @ np.linalg.inv(K)


def warp(prior, Hc):
    """prior (h, w) float32 carried by the homography Hc (src -> dst), bilinear, zero outside (as MN.carried)."""
    h, w = prior.shape
    return cv2.warpPerspective(np.ascontiguousarray(prior, np.float32), Hc, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


MIRROR = np.array([[-1.0, 0, W - 1], [0, 1, 0], [0, 0, 1]])


def spurious(rng, allowed, h=H, w=W):
    """1-3 gaussian blobs (peak 0.3-1, sigma 1.5-6 px) centred on random allowed pixels (never-moved surfaces) -> (h, w) float32."""
    out = np.zeros((h, w), np.float32)
    ys, xs = np.nonzero(allowed)
    if len(ys) == 0: return out
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(int(rng.integers(1, 4))):
        j = int(rng.integers(len(ys))); a = rng.uniform(0.3, 1.0); s = rng.uniform(1.5, 6.0)
        out = np.maximum(out, (a * np.exp(-((yy - ys[j]) ** 2 + (xx - xs[j]) ** 2) / (2 * s * s))).astype(np.float32))
    return out
