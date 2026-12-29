"""The on-board network (design 042): per pixel, from this frame and the frame before carried by the sensors' camera
step, what it is - sky / moving solid / floor / still thing / the robot itself - and whether it is a mover's light
(shadow, reflection). One family, sized by its width and input size, to pick the largest that runs in real time on the
robot's NPU (plain 3x3 convolutions, batch norm, ReLU, nearest upsampling: what the RK3566's rknn runs well).
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASS = 5  # 0 sky, 1 moving solid, 2 floor, 3 still thing, 4 robot
N_KIND = 3  # boundary kind (design 043): 0 a mover's outline, 1 the movers' light's outline, 2 anything else
IN_CH = 7  # this frame (3), the frame before carried by the camera step (3), where that carried frame is valid (1)
FLOW_CH = 2  # (user 2026-11-21) optional: the residual motion measured between the carried frame and this one (DIS flow)
FLOW_SCALE = 8.0  # px at the net's size per unit of input


def residual_flow(now, prev_carried, valid):
    """The motion the camera's step does not explain (user 2026-11-21): DIS optical flow (ultrafast preset) from the
    frame before, carried by the sensors' step, to this frame, at the net's size; zero where the carried frame is
    not valid. uint8 (h, w, 3) x2, bool (h, w) -> float32 (h, w, 2) in units of FLOW_SCALE px, clipped to +-4.
    A measurement, not a guess: a plain face moves only at its border, the flow says so there whatever its colour."""
    g0 = cv2.cvtColor(np.ascontiguousarray(prev_carried), cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(np.ascontiguousarray(now), cv2.COLOR_RGB2GRAY)
    dis = getattr(residual_flow, "_dis", None)
    if dis is None:
        dis = residual_flow._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    fl = dis.calc(g0, g1, None)
    fl[~valid] = 0
    return np.clip(fl / FLOW_SCALE, -4, 4).astype(np.float32)


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class MotionNet(nn.Module):
    """A U-Net: four stages down (x2 each), back up with skips; outputs at the input's size."""

    def __init__(self, width=16, depth=4, boundary=False, in_ch=IN_CH):
        super().__init__()
        ch = [width * 2**i for i in range(depth + 1)]
        self.in_ch = in_ch
        self.stem = block(in_ch, ch[0])
        self.down = nn.ModuleList([block(ch[i], ch[i + 1], 2) for i in range(depth)])
        self.up = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(depth))])
        self.cls = nn.Conv2d(ch[0], N_CLASS, 1)
        self.light = nn.Conv2d(ch[0], 1, 1)
        self.width, self.depth = width, depth
        self.boundary = boundary
        if boundary:  # design 043: on colour boundaries, what the boundary is and which side the mover is on
            self.kind = nn.Conv2d(ch[0], N_KIND, 1)
            self.own = nn.Conv2d(ch[0], 2, 1)

    def forward(self, x):
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        y = skips.pop()
        for u in self.up:
            s = skips.pop()
            y = u(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="nearest"), s], 1))
        if self.boundary:
            return self.cls(y), self.light(y), self.kind(y), self.own(y)
        return self.cls(y), self.light(y)


def macs(net, h, w):
    """Multiply-accumulates of one forward pass (convolutions only)."""
    total = [0]

    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            total[0] += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]

    hs = [m.register_forward_hook(hook) for m in net.modules()]
    with torch.no_grad():
        net.eval()(torch.zeros(1, getattr(net, "in_ch", IN_CH), h, w))
    for x in hs:
        x.remove()
    return total[0]


def carried(prev, rel, step, normal, height, K):
    """The frame before, carried to now by the floor-plane homography of the sensors' step (as the lite tracker's
    prediction): K (R + t n^T / d) K^-1; and where it is valid."""
    Hp = K @ (rel + np.outer(step, normal) / max(float(height), 1e-6)) @ np.linalg.inv(K)
    h, w = prev.shape[:2]
    out = cv2.warpPerspective(prev, Hp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid = cv2.warpPerspective(np.ones((h, w), np.uint8), Hp, (w, h), flags=cv2.INTER_NEAREST) > 0
    return out, valid


def inputs(now, prev_carried, valid, flow=False, extra=None):
    """uint8 pictures -> the net's input tensor (1, 7, h, w); with flow (1, 9, h, w): + residual_flow; extra (h, w, c)
    float32 channels appended last (design 055 T7f: epi_cue.epi_channels)."""
    parts = [now.astype(np.float32) / 255, prev_carried.astype(np.float32) / 255, valid[..., None].astype(np.float32)]
    if flow:
        parts.append(residual_flow(now, prev_carried, valid))
    if extra is not None:
        parts.append(extra.astype(np.float32))
    x = np.concatenate(parts, -1)
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def refine(rgb, q_move, p_light, decided, p_floor=None):
    """The outline from colour regions (user, 2026-11-17): around each place the net's evidence calls moving (the
    equal-prior output q_move > 1/2), colour-uniform regions (edges where the colour gradient is beyond the window's
    noise: chi2(alpha, 6) units of its median); a region is the mover's when the evidence along its own border says
    moving more than not (mean log-odds of q_move > 0) - a plain face moves only at its border, the whole face is then
    taken - and its inside is not the movers' light (mean calibrated p_light <= 1/2) nor floor (mean calibrated p_floor <=
    1/2: a shadow is a darker patch of floor). A region reaching the window's
    inner edge runs on beyond what was seen: unknown, not taken. Returns `decided` (the calibrated decision) united with
    the regions taken. rgb uint8 (h, w, 3); q_move, p_light float (h, w); decided bool (h, w)."""
    import motion_evidence as ME

    out = decided.copy()
    n, _, stats, _ = cv2.connectedComponentsWithStats((q_move > 0.5).astype(np.uint8))
    lo = np.log(np.clip(q_move, 1e-4, 1 - 1e-4) / np.clip(1 - q_move, 1e-4, 1))
    level, med = ME.chi2_level(ME.ALPHA, 6), ME.chi2_level(0.5, 6)
    H, W = q_move.shape
    for k in range(1, n):
        x, y, bw, bh, _a = stats[k]
        pad = max(bw, bh)
        x0, x1, y0, y1 = max(0, x - pad), min(W, x + bw + pad), max(0, y - pad), min(H, y + bh + pad)
        win = rgb[y0:y1, x0:x1].astype(np.float32)
        g2 = sum(cv2.Sobel(win[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(win[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))
        edge = g2 > max(float(np.median(g2)) / med, 1e-3) * level
        m, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
        # a region's border: its pixels with a 4-neighbour of another label (another region or an edge)
        pad_reg = np.pad(reg, 1, mode="edge")
        border = (reg > 0) & ((pad_reg[:-2, 1:-1] != reg) | (pad_reg[2:, 1:-1] != reg) | (pad_reg[1:-1, :-2] != reg) | (pad_reg[1:-1, 2:] != reg))
        cnt = np.bincount(reg[border], minlength=m).astype(float)
        mean_lo = np.bincount(reg[border], lo[y0:y1, x0:x1][border], m) / np.maximum(cnt, 1)
        size = np.bincount(reg.ravel(), minlength=m)
        light = np.bincount(reg.ravel(), p_light[y0:y1, x0:x1].ravel(), m) / np.maximum(size, 1)
        touch = np.zeros(m, bool)
        if y0 > 0:
            touch[np.unique(reg[0, :])] = True
        if y1 < H:
            touch[np.unique(reg[-1, :])] = True
        if x0 > 0:
            touch[np.unique(reg[:, 0])] = True
        if x1 < W:
            touch[np.unique(reg[:, -1])] = True
        take = (mean_lo > 0) & (light <= 0.5) & ~touch & (cnt > 0)
        if p_floor is not None:
            # a shadow is a darker patch of floor: the net calls it floor far more surely than light (its labels:
            # floor + light); a region it calls floor more likely than not is not the mover
            floor = np.bincount(reg.ravel(), p_floor[y0:y1, x0:x1].ravel(), m) / np.maximum(size, 1)
            take &= floor <= 0.5
        take[0] = False
        if take.any():
            r = cv2.dilate(np.isin(reg, np.nonzero(take)[0]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            out[y0:y1, x0:x1] |= r
    return out


def upsample_decision(p, light, size):
    """The decision 'moving' at the picture's size from the classes' probabilities carried there bilinearly (the
    decision made at the net's size and enlarged was blocky: ~0.29 of a smooth ball's mask outside it); and p(light)
    there. Done only where it can be 'moving' (speed, 2026-11-18; the same result): a pixel whose interpolated p(moving)
    is the largest of the 5 has it >= 1/5, so one of its 4 net-size neighbours has p(moving) >= 1/5; around those
    (+1 net pixel), each window enlarged with a 1-pixel margin (the bilinear weights then match the whole picture's).
    Elsewhere: not moving, light 0 (light is read only on the moving blobs). p (5, h, w), light (h, w)."""
    W, H = size
    h, w = p.shape[1:]
    s = W // w
    mask = np.zeros((H, W), bool)
    lf = np.zeros((H, W), np.float32)
    if s * w != W or s * h != H:  # not a whole scale: the whole picture
        pf = cv2.resize(np.ascontiguousarray(p.transpose(1, 2, 0)).astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        return pf.argmax(-1) == 1, cv2.resize(light.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    cand = cv2.dilate((p[1] >= 0.2).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    stack = np.ascontiguousarray(np.concatenate([p, light[None]], 0).transpose(1, 2, 0)).astype(np.float32)
    for k in range(1, n):
        x, y, bw, bh, _a = stats[k]
        x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), min(w, x + bw + 1), min(h, y + bh + 1)
        up = cv2.resize(stack[y0:y1, x0:x1], ((x1 - x0) * s, (y1 - y0) * s), interpolation=cv2.INTER_LINEAR)
        # keep the box itself (the margin's own outputs are clamped differently, except at the picture's edge)
        ix0, iy0 = (x - x0) * s, (y - y0) * s
        if x0 == 0:
            ix0 = 0
        if y0 == 0:
            iy0 = 0
        ix1 = (x + bw - x0) * s if x1 < w else (x1 - x0) * s
        iy1 = (y + bh - y0) * s if y1 < h else (y1 - y0) * s
        sub = up[iy0:iy1, ix0:ix1]
        X0, Y0 = x0 * s + ix0, y0 * s + iy0
        mask[Y0:Y0 + sub.shape[0], X0:X0 + sub.shape[1]] |= sub[..., :5].argmax(-1) == 1
        lf[Y0:Y0 + sub.shape[0], X0:X0 + sub.shape[1]] = sub[..., 5]
    return mask, lf


class Runner:
    """A trained net for the tracker (design 042/043): this frame and the one before (carried by the sensors' step),
    at the net's size; out at the picture's size: the calibrated decision 'moving' (argmax), p(moving), p(light)."""

    def __init__(self, name, which="last"):
        from pathlib import Path

        ck = torch.load(Path(__file__).parent / f"models/motion_net/{name}/{which}.pt", map_location="cpu", weights_only=False)
        self.meta = m = ck["meta"]
        self.flow = bool(m.get("flow", False))
        self.epi = bool(m.get("epi", False))  # design 055 T7f (Be7f): + 2 channels of the parallax-test cue (epi_cue)
        self.net = MotionNet(m["width"], boundary=m.get("boundary", False), in_ch=IN_CH + FLOW_CH * self.flow + 2 * self.epi)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.cw = np.array(m["class_weights"])
        self.pw = float(m["light_pos_weight"])
        self.timing = {}

    def __call__(self, now, prev, rel, step, normal, height, K_full, past=None, mid=None):
        """past / mid (nets with epi only): (picture, R, t, normal, height) of the frame k back / k // 2 back, the camera
        step from it to now (epi_cue.history_pairs gives them from a history); None: the 1-frame cue."""
        import time as _t
        t_in = _t.perf_counter()
        h, w = self.meta["h"], self.meta["w"]
        K = K_full.copy()
        K[:2] *= w / now.shape[1]
        a = cv2.resize(now, (w, h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(prev, (w, h), interpolation=cv2.INTER_AREA)
        pc, valid = carried(b, rel, step, normal, height, K)
        extra = None
        if self.epi:
            import epi_cue
            t_e = _t.perf_counter()
            rs = lambda q: None if q is None else (cv2.resize(q[0], (w, h), interpolation=cv2.INTER_AREA),) + tuple(q[1:])
            extra = epi_cue.epi_channels(a, b, rel, step, normal, height, K, rs(past), rs(mid))
            self.timing.setdefault("epi", []).append(_t.perf_counter() - t_e)
        import time as _t
        t0 = _t.perf_counter()
        with torch.no_grad():
            outs = self.net(inputs(a, pc, valid, self.flow, extra))
        t1 = _t.perf_counter()
        p = torch.softmax(outs[0], 1)[0].numpy() / self.cw[:, None, None]
        p = p / p.sum(0, keepdims=True)
        light = 1.0 / (1.0 + np.exp(-(outs[1][0, 0].numpy() - np.log(self.pw))))
        size = (now.shape[1], now.shape[0])
        out = {"mask": None, "light": None}
        out["mask"], out["light"] = upsample_decision(p, light, size)
        # at the net's size, for the colour-region refinement around the target (NET_REFINE): the equal-prior
        # p(moving) and the calibrated p(light)
        out["q_lo"] = torch.softmax(outs[0], 1)[0, 1].numpy().astype(np.float32)
        out["light_lo"] = light.astype(np.float32)
        # CPU around the net (on the robot the net itself runs on the NPU): resize, carry, input; then the output
        # carried to the picture's size
        self.timing.setdefault("pre", []).append(t0 - t_in)
        self.timing.setdefault("post", []).append(_t.perf_counter() - t1)
        if os.environ.get("LITE_TIMING") and len(self.timing["pre"]) % 30 == 0:
            print("NETCPU", {k: round(1000 * float(np.median(v)), 2) for k, v in self.timing.items()}, flush=True)
        return out

if __name__ == "__main__":
    for (h, w) in ((160, 90), (320, 180)):
        for width in (8, 12, 16, 24, 32, 48):
            net = MotionNet(width)
            n = sum(p.numel() for p in net.parameters())
            print(f"input {w}x{h} width {width:2d}: {macs(net, h, w) / 1e9:6.2f} GMAC, {n / 1e6:5.2f} M params")

