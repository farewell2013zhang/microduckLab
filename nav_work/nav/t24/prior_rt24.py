"""t24/prior_rt24.py = t23/prior_rt.py + T24 output-level temporal prior (no training), env FUSE (unset/'0' = off = prior_rt exactly):
  FUSE=a:d      p1' = max(p1, d * P)                                  (P = previous net frame's FUSED p(moving), warped by the camera steps)
  FUSE=b:d:pm   logit p1' = logit p1 + clip(logit(d * P), 0, logit pm)   (logit residual, positive-only prior, clipped at pm)
  the other 4 calibrated classes are rescaled by (1 - p1') / (1 - p1) (sum stays 1); the mask is the same argmax decision on the fused p;
  q_lo = fused raw softmax (p' * class weights, renormalised); light unchanged; 'p1' returned = fused p1 (stored as next prior).
t23/prior_rt.py: run a T23 prior net (meta prior=True, in_ch 10) or a plain net in sequence.
PriorState: per camera frame call step(H) with the net-size floor homography of the step INTO this frame (prior23.hom with the frame
before's floor; None on a gap / unknown) - it composes the steps since the last net frame; at a net frame prior() gives the carried
previous calibrated p(moving) (zeros if none / broken chain), then set(p1) stores the new one.
net_call_p: t7s/fast_s.net_call (+ prior channel) -> out dict as fast_s (mask, light, q_lo, light_lo) + 'p1' (calibrated p(moving),
net size)."""
import sys, numpy as np, torch, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23')
import prior23 as P


class PriorState:
    def __init__(self, h=P.H, w=P.W):
        self.h, self.w = h, w; self.p = None; self.Hacc = None

    def step(self, Hf):
        if Hf is None: self.p = None; self.Hacc = None
        elif self.Hacc is not None: self.Hacc = Hf @ self.Hacc

    def prior(self):
        if self.p is None or self.Hacc is None: return np.zeros((self.h, self.w), np.float32)
        return P.warp(self.p, self.Hacc)

    def set(self, p1):
        self.p = np.asarray(p1, np.float32); self.Hacc = np.eye(3)


def is_prior(R):
    return bool(R.meta.get('prior', False))


def load_runner(name):
    """motion_net.Runner with the right input width for prior nets."""
    import motion_net as MN
    from pathlib import Path
    if True:
        ck = torch.load(Path(MN.__file__).parent / f'models/motion_net/{name}/last.pt', map_location='cpu', weights_only=False)
        if not ck['meta'].get('prior'):
            return MN.Runner(name)
        R = MN.Runner.__new__(MN.Runner)
        R.meta = m = ck['meta']; R.flow = False; R.epi = True
        R.net = MN.MotionNet(m['width'], boundary=m.get('boundary', False), in_ch=m['in_ch']); R.net.load_state_dict(ck['state']); R.net.eval()
        R.cw = np.array(m['class_weights']); R.pw = float(m['light_pos_weight']); R.timing = {}
        return R


def net_call_p(R, vpy, now, prev, a, b, rel, step, normal, height, K_full, extra, prior=None):
    import time as _t
    from motion_net import carried, inputs
    t_in = _t.perf_counter()
    h, w = R.meta["h"], R.meta["w"]
    K = K_full.copy(); K[:2] *= w / now.shape[1]
    pc, valid = carried(b, rel, step, normal, height, K)
    if is_prior(R):
        extra = np.concatenate([extra, (np.zeros((h, w), np.float32) if prior is None else prior)[..., None]], -1)
    t0 = _t.perf_counter()
    with torch.no_grad():
        outs = R.net(inputs(a, pc, valid, R.flow, extra))
    t1 = _t.perf_counter()
    sm = torch.softmax(outs[0], 1)[0].numpy()
    p = sm / R.cw[:, None, None]
    p = p / p.sum(0, keepdims=True)
    if FUSE[0] != '0' and prior is not None:
        p, sm = fuse(p, prior, R.cw)
    light = 1.0 / (1.0 + np.exp(-(outs[1][0, 0].numpy() - np.log(R.pw))))
    mask, lf = vpy.upsample_decision(np.ascontiguousarray(p, np.float64), np.ascontiguousarray(light, np.float32), now.shape[1], now.shape[0])
    out = {"mask": mask, "light": lf, "q_lo": sm[1].astype(np.float32), "light_lo": light.astype(np.float32), "p1": p[1].astype(np.float32)}
    R.timing.setdefault("pre", []).append(t0 - t_in)
    R.timing.setdefault("post", []).append(_t.perf_counter() - t1)
    return out


import os
FUSE = os.environ.get('FUSE', '0').split(':')


def fuse(p, P, cw):
    """p (5, h, w) calibrated, P (h, w) warped previous fused p1 -> fused p, raw softmax."""
    p = p.astype(np.float64); p1 = p[1]; dP = float(FUSE[1]) * np.asarray(P, np.float64)
    if FUSE[0] == 'a':
        q = np.maximum(p1, dP)
    else:
        lg = lambda x: np.log(x / (1 - x))
        e = 1e-6; pm = float(FUSE[2])
        q = 1 / (1 + np.exp(-(lg(np.clip(p1, e, 1 - e)) + np.clip(lg(np.clip(dP, e, 1 - e)), 0, lg(pm)))))
    sc = (1 - q) / np.maximum(1 - p1, 1e-9)
    out = p * sc[None]; out[1] = q
    out = out / out.sum(0, keepdims=True)
    sm = out * np.asarray(cw)[:, None, None]; sm = sm / sm.sum(0, keepdims=True)
    return out, sm.astype(np.float32)
