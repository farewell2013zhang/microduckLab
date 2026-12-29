#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "huggingface_hub", "onnx"]
# ///
"""Two questions per pixel. What is it, one answer. What lies over it, any number of answers.

From a single frame, because what a thing is shows in one look; whether it moves is decided later
from many frames. Surface: 0 background, 1 object, moving or not, 2 floor, 3 robot.
Over it: shade, reflection. Light does not compete with what it falls on.

Runs here on a few frames, or as an HF job with --hub.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SURFACES = ("background", "object", "floor", "robot")
# labels on disk: 0 background, 1 object, 2 floor, 3 shadow, 4 reflection, 5 still object, 6 robot
TO_SURFACE = torch.tensor([0, 1, 2, 2, 2, 1, 3])
COLOUR = [4, 5, 6]  # the input stack ends in the newest frame in colour


def block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False),
        nn.Conv2d(a, b, 1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    )


class ConceptNet(nn.Module):
    def __init__(self, inputs: int = 3, width: int = 16):
        super().__init__()
        w = width
        self.first = nn.Sequential(nn.Conv2d(inputs, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.down1 = nn.Sequential(nn.MaxPool2d(2), block(w, w * 2), block(w * 2, w * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), block(w * 2, w * 4), block(w * 4, w * 4))
        self.up1 = block(w * 6, w * 2)
        self.up2 = block(w * 3, w)
        self.surface = nn.Conv2d(w, len(SURFACES), 1)
        self.over = nn.Conv2d(w, 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.first(x)
        b = self.down1(a)
        c = self.down2(b)
        up = F.interpolate(c, size=b.shape[2:], mode="bilinear", align_corners=False)
        up = self.up1(torch.cat([up, b], 1))
        up = F.interpolate(up, size=a.shape[2:], mode="bilinear", align_corners=False)
        up = self.up2(torch.cat([up, a], 1))
        return self.surface(up), self.over(up)


def load(pattern: str, limit: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for path in sorted(glob.glob(pattern)):
        data = np.load(path)
        xs.append(torch.from_numpy(data["x"][..., COLOUR]).permute(0, 3, 1, 2))
        ys.append(torch.from_numpy(data["y"]).long())
    x, y = torch.cat(xs), torch.cat(ys)
    return (x[:limit], y[:limit]) if limit else (x, y)


def targets(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    surface = TO_SURFACE.to(y.device)[y]
    over = torch.stack([y == 3, y == 4], 1).float()
    return surface, over


def dice(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)


def loss_fn(surface_logits, over_logits, surface, over, weights):
    ce = F.cross_entropy(surface_logits, surface, weight=weights)
    moving = (surface == 1).float()
    d = dice(torch.softmax(surface_logits, 1)[:, 1], moving)[moving.sum((1, 2)) > 0]
    bce = F.binary_cross_entropy_with_logits(over_logits, over, pos_weight=torch.tensor([20.0, 4.0], device=over.device)[None, :, None, None])
    return ce + (d.mean() if len(d) else 0.0) + bce


@torch.no_grad()
def evaluate(net, x, y, device) -> dict:
    net.eval()
    inter, union = torch.zeros(len(SURFACES), device=device), torch.zeros(len(SURFACES), device=device)
    o_i, o_u = torch.zeros(2, device=device), torch.zeros(2, device=device)
    found = objects = 0
    for i in range(0, len(x), 64):
        s, o = net(x[i : i + 64].to(device).float() / 255)
        surface, over = targets(y[i : i + 64].to(device))
        pick = s.argmax(1)
        for k in range(len(SURFACES)):
            inter[k] += ((pick == k) & (surface == k)).sum()
            union[k] += ((pick == k) | (surface == k)).sum()
        hit = torch.sigmoid(o) > 0.5
        o_i += (hit & (over > 0)).sum((0, 2, 3))
        o_u += (hit | (over > 0)).sum((0, 2, 3))
        truth = surface == 1
        objects += int(truth.any(1).any(1).sum())
        found += int(((pick == 1) & truth).any(1).any(1).sum())
    net.train()
    iou = (inter / union.clamp(min=1)).tolist()
    return {
        **{f"iou_{n}": round(v, 3) for n, v in zip(SURFACES, iou)},
        "iou_shade": round((o_i[0] / o_u[0].clamp(min=1)).item(), 3),
        "iou_reflection": round((o_i[1] / o_u[1].clamp(min=1)).item(), 3),
        "found_pct": round(100 * found / max(1, objects), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/concepts")
    ap.add_argument("--out", default="models/concepts_v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--hub", help="dataset repo holding the data; also receives the model")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print("device", device, flush=True)
    data = args.data
    if args.hub:
        from huggingface_hub import snapshot_download

        data = snapshot_download(args.hub, repo_type="dataset", allow_patterns=["train_*", "val_*"])
    x, y = load(f"{data}/train_*.npz", args.limit)
    vx, vy = load(f"{data}/val_*.npz", args.limit and args.limit // 4)
    print("samples", len(x), len(vx), flush=True)
    net = ConceptNet(width=args.width).to(device)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    weights = torch.tensor([1.0, 3.0, 1.0, 1.0], device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, history = -9.0, []
    started = time.time()
    for epoch in range(args.epochs):
        order = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), args.batch):
            pick = order[i : i + args.batch]
            batch, label = x[pick].to(device).float() / 255, y[pick].to(device)
            if torch.rand(1) < 0.5:
                batch, label = batch.flip(3), label.flip(2)
            batch = (batch * (0.8 + 0.4 * torch.rand(len(pick), 1, 1, 1, device=device))).clamp(0, 1)
            surface, over = targets(label)
            s, o = net(batch)
            loss = loss_fn(s, o, surface, over, weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(pick)
        sched.step()
        row = {"epoch": epoch, "loss": round(total / len(x), 4), "minutes": round((time.time() - started) / 60, 1), **evaluate(net, vx, vy, device)}
        history.append(row)
        print(json.dumps(row), flush=True)
        score = row["iou_object"]
        if score > best:
            best = score
            torch.save({"state": net.state_dict(), "width": args.width, "row": row}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))
    if args.hub:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=str(out), repo_id=args.hub, repo_type="dataset", path_in_repo=f"models/{out.name}")
        print("uploaded", flush=True)


if __name__ == "__main__":
    main()
