"""t7s/fast_s.py: speed-only replacements for the CPU parts around the net (same outputs, checked by check_fast_s.py).
FixFast: t7g fix_g.Fix('epi:mean:0.1') - blob pixels gathered once in row-major order per label (stable sort of the
  labelled pixels only), so each blob's mean is numpy's mean of the same float32 values in the same order; the 51x51
  dilation of the target mask only on its box (+25 px).
net_post_rs(runner, outs, size): Runner.__call__'s post part with vpy.upsample_decision (Rust port) for the Python one."""
import numpy as np, cv2, torch


class FixFast:
    def __init__(self, mode):
        assert mode.startswith('epi:mean:'); self.tau = float(mode.split(':')[2]); self.last = None

    def __call__(self, no, ep, trk):
        self.last = None
        m = (no['mask'] > 0).astype(np.uint8)
        nl, lab = cv2.connectedComponents(m, connectivity=8)
        if nl <= 1:
            return no
        s = np.expm1(ep[..., 0] * 4.0); c = np.expm1(ep[..., 1] * 4.0)
        sc = cv2.resize((s * np.minimum(c, 1.0)).astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
        om = trk.object_mask if trk.tracking else None
        keep_lab = set()
        if om is not None and om.any():
            ys, xs = np.nonzero(om)
            H, W = om.shape
            x0, x1, y0, y1 = max(xs.min() - 25, 0), min(xs.max() + 26, W), max(ys.min() - 25, 0), min(ys.max() + 26, H)
            od = cv2.dilate((om[y0:y1, x0:x1] > 0).astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
            lb = lab[y0:y1, x0:x1]
            keep_lab = set(np.unique(lb[od & (lb > 0)]).tolist())
        lf = lab.ravel(); idx = np.flatnonzero(lf)
        ls = lf[idx]; order = np.argsort(ls, kind='stable'); ls = ls[order]; idx = idx[order]
        cuts = np.searchsorted(ls, np.arange(1, nl + 1))
        scf = sc.ravel()
        drop = []
        for l in range(1, nl):
            if l in keep_lab:
                continue
            v = scf[idx[cuts[l - 1]:cuts[l]]]
            if v.mean() < self.tau:
                drop.append(l)
        if drop:
            no = dict(no); mm = no['mask'].copy(); mm[np.isin(lab, drop)] = 0; no['mask'] = mm
        self.last = [nl - 1, len(drop)]
        return no


def net_call(R, vpy, now, prev, a, b, rel, step, normal, height, K_full, extra):
    """motion_net.Runner.__call__ (Be7f, no flow, epi channels given as `extra`) with the net-size pictures a / b given
    (the same cv2.resize INTER_AREA the Runner makes) and the post part's upsample_decision in Rust (vpy). Fills
    R.timing pre / post like the Runner."""
    import time as _t
    from motion_net import carried, inputs
    t_in = _t.perf_counter()
    h, w = R.meta["h"], R.meta["w"]
    K = K_full.copy(); K[:2] *= w / now.shape[1]
    pc, valid = carried(b, rel, step, normal, height, K)
    t0 = _t.perf_counter()
    with torch.no_grad():
        outs = R.net(inputs(a, pc, valid, R.flow, extra))
    t1 = _t.perf_counter()
    sm = torch.softmax(outs[0], 1)[0].numpy()
    p = sm / R.cw[:, None, None]
    p = p / p.sum(0, keepdims=True)
    light = 1.0 / (1.0 + np.exp(-(outs[1][0, 0].numpy() - np.log(R.pw))))
    mask, lf = vpy.upsample_decision(np.ascontiguousarray(p, np.float64), np.ascontiguousarray(light, np.float32), now.shape[1], now.shape[0])
    out = {"mask": mask, "light": lf, "q_lo": sm[1].astype(np.float32), "light_lo": light.astype(np.float32)}
    R.timing.setdefault("pre", []).append(t0 - t_in)
    R.timing.setdefault("post", []).append(_t.perf_counter() - t1)
    return out
