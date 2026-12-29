"""t23/prior_rt.py: run a T23 prior net (meta prior=True, in_ch 10) or a plain net in sequence.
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
    light = 1.0 / (1.0 + np.exp(-(outs[1][0, 0].numpy() - np.log(R.pw))))
    mask, lf = vpy.upsample_decision(np.ascontiguousarray(p, np.float64), np.ascontiguousarray(light, np.float32), now.shape[1], now.shape[0])
    out = {"mask": mask, "light": lf, "q_lo": sm[1].astype(np.float32), "light_lo": light.astype(np.float32), "p1": p[1].astype(np.float32)}
    R.timing.setdefault("pre", []).append(t0 - t_in)
    R.timing.setdefault("post", []).append(_t.perf_counter() - t1)
    return out
