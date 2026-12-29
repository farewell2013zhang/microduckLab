#!/usr/bin/env python3
"""A small network: aligned frames in, "what really moves" out, for each pixel.

  python train_motion.py --epochs 30 --out models/motion_v1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False),
        nn.Conv2d(a, b, 1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    )


class MotionNet(nn.Module):
    """A three-level U-Net of depthwise convolutions, which is what a small NPU runs well."""

    def __init__(self, inputs: int = 7, width: int = 16):
        super().__init__()
        w = width
        self.first = nn.Sequential(nn.Conv2d(inputs, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.down1 = nn.Sequential(nn.MaxPool2d(2), block(w, w * 2), block(w * 2, w * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), block(w * 2, w * 4), block(w * 4, w * 4))
        self.up1 = block(w * 6, w * 2)
        self.up2 = block(w * 3, w)
        self.last = nn.Conv2d(w, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.first(x)
        b = self.down1(a)
        c = self.down2(b)
        up = F.interpolate(c, size=b.shape[2:], mode="bilinear", align_corners=False)
        up = self.up1(torch.cat([up, b], 1))
        up = F.interpolate(up, size=a.shape[2:], mode="bilinear", align_corners=False)
        return self.last(self.up2(torch.cat([up, a], 1)))


def load(pattern: str) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for path in sorted(Path().glob(pattern)):
        data = np.load(path)
        xs.append(torch.from_numpy(data["x"]).permute(0, 3, 1, 2))  # still uint8, so this fits in 8 GB
        ys.append(torch.from_numpy(data["y"]).unsqueeze(1))
    return torch.cat(xs), torch.cat(ys)


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Moving pixels are about 1% of all pixels; plain cross-entropy would learn to say "nothing".
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(8.0))
    p = torch.sigmoid(logits)
    overlap = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * overlap + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice[y.sum((1, 2, 3)) > 0].mean().nan_to_num(0.0)


@torch.no_grad()
def evaluate(net: nn.Module, x: torch.Tensor, y: torch.Tensor, threshold: float = 0.5, min_pixels: int = 6) -> dict:
    net.eval()
    ious, hits, alarms, empties, objects = [], 0, 0, 0, 0
    for i in range(0, len(x), 32):
        pred = torch.sigmoid(net(x[i : i + 32].float() / 255)) > threshold
        truth = y[i : i + 32] > 0
        for p, t in zip(pred, truth):
            if t.any():
                objects += 1
                ious.append(((p & t).sum() / (p | t).sum().clamp(min=1)).item())
                hits += int((p & t).sum() > 0)
            else:
                empties += 1
                alarms += int(p.sum() >= min_pixels)
    net.train()
    return {
        "iou_on_objects": round(float(np.mean(ious)), 3),
        "objects_found_pct": round(100 * hits / max(1, objects), 1),
        "false_alarm_on_empty_pct": round(100 * alarms / max(1, empties), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--out", default="models/motion_v1")
    ap.add_argument("--train", default="data/train.npz")
    ap.add_argument("--val", default="data/val.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    x, y = load(args.train)
    vx, vy = load(args.val)
    net = MotionNet(width=args.width)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for epoch in range(args.epochs):
        started = time.time()
        order = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), args.batch):
            pick = order[i : i + args.batch]
            batch, target = x[pick].float() / 255, y[pick].float()
            if torch.rand(1) < 0.5:  # the world looks the same mirrored
                batch, target = batch.flip(3), target.flip(3)
            batch = batch * (0.8 + 0.4 * torch.rand(len(pick), 1, 1, 1))  # brightness
            loss = loss_fn(net(batch.clamp(0, 1)), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(pick)
        sched.step()
        row = {"epoch": epoch, "loss": round(total / len(x), 4), "s": round(time.time() - started), **evaluate(net, vx, vy)}
        history.append(row)
        print(json.dumps(row), flush=True)
        score = row["iou_on_objects"] - row["false_alarm_on_empty_pct"] / 100
        if score > best:
            best = score
            torch.save({"state": net.state_dict(), "width": args.width, "row": row}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print("best", torch.load(out / "best.pt", weights_only=False)["row"])


if __name__ == "__main__":
    main()
