#!/usr/bin/env python3
"""Light from one frame, learned from video alone (pilot).

The net sees one frame and gives the light on it, S (log, per colour: highlights and mirror images
have colour). The surface itself is then the frame / S. Nothing tells it what a surface looks like:
it learns that the same surface point, seen in nearby frames (found by depth and the camera's
motion), shows the same frame / S. A shadow, highlight or mirror image moves over a surface or
changes; the only way to keep frame / S the same is to put it in S. Light is mostly smooth or in
patches, not fine like a texture: S's gradient costs, except where depth jumps (other surface, other
light). S's mean is 1 (else surface x c and light / c say the same).

A light edge is then where S has the edge and frame / S does not. The material-only picture is
used to EVALUATE that, never to train.

  python train_light.py --data data/light_edges/pilot --steps 3000
"""

from __future__ import annotations

import argparse
import os
import glob
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import light_edge_teacher as LT
from train_concepts import block

SCALE = 4  # 640x360 -> 160x90 for the pilot
OFFSETS = (-4, -2, 2, 4)
EPS = 0.02  # log(I + EPS): keeps black from going to -inf; I in 0..1


class LightNet(nn.Module):
    """ConceptNet's small U-Net, one 3-channel output: log light."""

    def __init__(self, width: int = 16):
        super().__init__()
        w = width
        self.first = nn.Sequential(nn.Conv2d(3, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.down1 = nn.Sequential(nn.MaxPool2d(2), block(w, w * 2), block(w * 2, w * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), block(w * 2, w * 4), block(w * 4, w * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), block(w * 4, w * 4), block(w * 4, w * 4))
        self.up0 = block(w * 8, w * 4)
        self.up1 = block(w * 6, w * 2)
        self.up2 = block(w * 3, w)
        self.out = nn.Conv2d(w, 3, 1)

    def forward(self, x):
        a = self.first(x)
        b = self.down1(a)
        c = self.down2(b)
        d = self.down3(c)
        up = self.up0(torch.cat([F.interpolate(d, size=c.shape[2:], mode="bilinear", align_corners=False), c], 1))
        up = self.up1(torch.cat([F.interpolate(up, size=b.shape[2:], mode="bilinear", align_corners=False), b], 1))
        up = self.up2(torch.cat([F.interpolate(up, size=a.shape[2:], mode="bilinear", align_corners=False), a], 1))
        return self.out(up)


def prepare(path: str) -> dict:
    """One clip at the pilot's size: frames, depth, and for each frame and offset where each pixel's
    surface point is in the other frame (and whether it is seen there)."""
    z = np.load(path)
    n, H, W = z["depth"].shape
    h, w = H // SCALE, W // SCALE
    K = z["K"].copy()
    K[:2] /= SCALE
    K[0, 2], K[1, 2] = (z['K'][0, 2] + 0.5) / SCALE - 0.5, (z['K'][1, 2] + 0.5) / SCALE - 0.5  # pixel centres: x_small = (x + 0.5) / SCALE - 0.5
    small = lambda a: np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in a])
    img = small(z["noisy"])
    depth = np.stack([d.astype(np.float32)[SCALE // 2 :: SCALE, SCALE // 2 :: SCALE][:h, :w] for d in z["depth"]])  # depth at the small pixel centres
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x, y = xx.ravel(), yy.ravel()
    corr = np.zeros((n, len(OFFSETS), h, w, 2), np.float32)
    seen = np.zeros((n, len(OFFSETS), h, w), bool)
    for t in range(n):
        X = LT.to_world(K, z["cam_pos"][t], z["cam_mat"][t], x, y, depth[t].ravel().astype(np.float64))
        for j, dt in enumerate(OFFSETS):
            s = t + dt
            if not 0 <= s < n:
                continue
            u, v, zz = LT.to_pixel(K, z["cam_pos"][s], z["cam_mat"][s], X)
            inside = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1) & (zz > 0)
            there = LT.sample(depth[s], u, v)
            ok = inside & (np.abs(there - zz) < LT.DEPTH_TOL * zz)
            corr[t, j] = np.stack([u, v], 1).reshape(h, w, 2)
            seen[t, j] = ok.reshape(h, w)
    albedo = small(z["albedo"])
    seg = np.stack([cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST) for s in z["seg"]])
    return {"img": img, "depth": depth, "corr": corr, "seen": seen, "albedo": albedo, "seg": seg, "movers": z["movers"], "K": K}


def log_img(img: torch.Tensor) -> torch.Tensor:
    return torch.log(img + EPS)


def bilinear(img: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """img (B,C,h,w) at pixel coords at (B,h,w,2), by gather (grid_sample's backward is missing on MPS;
    the coordinates are fixed, only img needs a gradient)."""
    B, C, h, w = img.shape
    u, v = at[..., 0].clamp(0, w - 1), at[..., 1].clamp(0, h - 1)
    x0, y0 = u.floor().clamp(max=w - 2), v.floor().clamp(max=h - 2)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    x0, y0 = x0.long(), y0.long()
    flat = img.contiguous().reshape(B, C, h * w)
    take = lambda yy, xx: flat.gather(2, (yy * w + xx).reshape(B, 1, h * w).expand(B, C, h * w).contiguous()).reshape(B, C, h, w)
    return (take(y0, x0) * (1 - fx) * (1 - fy) + take(y0, x0 + 1) * fx * (1 - fy)
            + take(y0 + 1, x0) * (1 - fx) * fy + take(y0 + 1, x0 + 1) * fx * fy)


def losses(net, img_t, img_s, corr, seen, depth_t, smooth_w):
    """img_*: (B,3,h,w) in 0..1; corr: (B,h,w,2) pixel coords in s; seen: (B,h,w); depth_t: (B,1,h,w)."""
    B, _, h, w = img_t.shape
    ls_t, ls_s = net(img_t), net(img_s)
    ls_t = ls_t - ls_t.mean(dim=(2, 3), keepdim=True)
    ls_s = ls_s - ls_s.mean(dim=(2, 3), keepdim=True)
    la_t, la_s = log_img(img_t) - ls_t, log_img(img_s) - ls_s
    la_s_here = bilinear(la_s, corr)
    diff = la_t - la_s_here
    robust = torch.sqrt(diff**2 + 0.01**2)  # Charbonnier: a few points that do not match (movers, cover) do not rule
    m = seen[:, None].float()
    consistency = (robust * m).sum() / (m.sum() * 3 + 1)
    inv = 1.0 / depth_t.clamp(min=1e-3)
    jump = lambda a, dim: (a.diff(dim=dim).abs() / torch.maximum(a.narrow(dim, 0, a.shape[dim] - 1), a.narrow(dim, 1, a.shape[dim] - 1)))
    free_x = torch.exp(-jump(inv, 3) / (4 * LT.DEPTH_TOL))  # a jump in depth: the light may jump too
    free_y = torch.exp(-jump(inv, 2) / (4 * LT.DEPTH_TOL))
    smooth = (ls_t.diff(dim=3).abs() * free_x).mean() + (ls_t.diff(dim=2).abs() * free_y).mean()
    return consistency, smooth, consistency + smooth_w * smooth


def edge_scores(net, clip, device):
    """Evaluation only. At the frame's edges: how much of the edge is light's, |grad log S| share, and
    the truth (material picture / depth jump) and whether a mover is near."""
    scores, truth, near = [], [], []
    LT.SIDE = 1.5  # the small picture: 3 px at full size are 0.75 here; 1.5 keeps the sides off the blur
    for t in range(4, len(clip["img"]) - 4, 2):
        img = clip["img"][t]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ys, xs, n = LT.edges(gray, max(LT.noise_sigma(gray), 0.5))
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().to(device) / 255
        with torch.no_grad():
            ls = net(x)[0].permute(1, 2, 0).cpu().numpy()
        la = np.log(img.astype(np.float32) / 255 + EPS) - ls
        side = lambda a, s: LT.sample(a.astype(np.float32), xs + s * LT.SIDE * n[:, 0], ys + s * LT.SIDE * n[:, 1])
        dS = np.abs(side(ls, 1) - side(ls, -1)).sum(1)
        dA = np.abs(side(la, 1) - side(la, -1)).sum(1)
        scores.append(dS / (dS + dA + 1e-6))
        tr, mv = LT.truth({"albedo": clip["albedo"], "depth": clip["depth"], "seg": clip["seg"], "movers": clip["movers"]}, t, ys, xs, n)
        truth.append(tr)
        near.append(mv)
    LT.SIDE = 3.0
    return np.concatenate(scores), np.concatenate(truth), np.concatenate(near)


def auc(score_light: np.ndarray, is_light: np.ndarray) -> float:
    """Chance a light edge scores above a boundary edge (0.5: no better than guessing)."""
    pos, neg = score_light[is_light], score_light[~is_light]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/light_edges/pilot")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    device = torch.device(os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
    t0 = time.time()
    clips = [prepare(p) for p in sorted(glob.glob(args.data + "/clip_*.npz"))]
    train, val = clips[: -args.val], clips[-args.val :]
    print(f"prepared {len(clips)} clips in {time.time() - t0:.0f}s; picture {clips[0]['img'].shape[1:3]}", flush=True)
    items = [(c, t, j) for c, clip in enumerate(train) for t in range(len(clip["img"])) for j in range(len(OFFSETS)) if clip["seen"][t, j].any()]
    net = LightNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        pick = [items[i] for i in rng.integers(len(items), size=args.batch)]
        img_t = as_t(np.stack([train[c]["img"][t] for c, t, j in pick])).permute(0, 3, 1, 2).contiguous().float() / 255
        img_s = as_t(np.stack([train[c]["img"][t + OFFSETS[j]] for c, t, j in pick])).permute(0, 3, 1, 2).contiguous().float() / 255
        corr = as_t(np.stack([train[c]["corr"][t, j] for c, t, j in pick]))
        seen = as_t(np.stack([train[c]["seen"][t, j] for c, t, j in pick]))
        depth = as_t(np.stack([train[c]["depth"][t] for c, t, j in pick]))[:, None].float()
        cons, smooth, loss = losses(net, img_t, img_s, corr, seen, depth, args.smooth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == args.steps:
            net.eval()
            s, tr, mv = zip(*[edge_scores(net, clip, device) for clip in val])
            s, tr, mv = np.concatenate(s), np.concatenate(tr).astype(bool), np.concatenate(mv).astype(bool)
            net.train()
            print(
                f"step {step} consistency {cons.item():.4f} smooth {smooth.item():.4f} | val AUC light vs boundary: still {auc(s[~mv], ~tr[~mv]):.3f} "
                f"near movers {auc(s[mv], ~tr[mv]):.3f} (light {int((~tr).sum())} boundary {int(tr.sum())}) | {time.time() - t0:.0f}s",
                flush=True,
            )
    if args.save:
        torch.save(net.state_dict(), args.save)


if __name__ == "__main__":
    main()
