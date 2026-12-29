"""Design 055 T7n: fine-tune / retrain a boundary MotionNet (same architecture as Bb: train_boundary.py) on a MIX of scene
folders, for generality (user 2026-12-04: extra sim data only if it carries over to never-trained pixels).

Data: the old datagen scenes (data/datagen, minus the val seeds 1140-1149) are always in the mix (nothing forgotten);
EXTRA_DIRS (':'-separated folders of s*.npz in datagen's format: rgb (n,h,w,3) uint8, label (n,h,w) uint8 [class in the
low 3 bits, 7 = unknown -> ignored by the class loss and kept out of the boundary labels; bit 3 = movers' light], rel,
step, normal, height (per frame), K_half) are added - this is also the door for real robot clips auto-labelled offline
later (IMU + frame-to-frame pixels): write them in the same format and list their folder here. Each epoch takes every
extra scene plus OLD_PER_EPOCH old scenes drawn at random (default: as many as the extra ones).

Augmentation AUG2=1 (camera variety, all photometric, same on both pictures unless said): colour (channel order / cast /
gray, p 0.5), gamma 0.7-1.4, blur sigma 0-1 px (p 0.3), pixel noise sd 0.5-4 (each picture its own), JPEG q 50-95
(p 0.3), exposure difference between the pictures 0.94-1.06.

Usage: [INIT=Bb] [MAX_LR=5e-4] [EXTRA_DIRS=...] [AUG2=1] python train_general.py NAME EPOCHS
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import boundary as B
import motion_net as MN
import train_boundary as TB
import train_motion_net as TR

IGNORE = 7


def augment2(x, rng):
    """uint8 (n, h, w, 7) -> float tensor (n, 7, h, w); see the module's doc."""
    x = x.astype(np.float32)
    out = np.empty_like(x)
    for i in range(len(x)):
        a, b, v = x[i, ..., 0:3], x[i, ..., 3:6], x[i, ..., 6:7]
        if rng.random() < 0.5:
            perm, cast = rng.permutation(3), rng.uniform(0.8, 1.2, 3).astype(np.float32)
            a, b = a[..., perm] * cast, b[..., perm] * cast
            if rng.random() < 0.2:
                g = np.array([0.299, 0.587, 0.114], np.float32)
                a, b = np.repeat((a * g).sum(-1, keepdims=True), 3, -1), np.repeat((b * g).sum(-1, keepdims=True), 3, -1)
        gam, gain = rng.uniform(0.7, 1.4), rng.uniform(0.8, 1.2)
        a = 255 * (np.clip(a, 0, 255) / 255) ** gam * gain
        b = 255 * (np.clip(b, 0, 255) / 255) ** gam * gain * rng.uniform(0.94, 1.06)
        if rng.random() < 0.3:
            s = float(rng.uniform(0.3, 1.0))
            a, b = cv2.GaussianBlur(a, (0, 0), s), cv2.GaussianBlur(b, (0, 0), s)
        sd = rng.uniform(0.5, 4.0)
        a = np.clip(a + rng.normal(0, sd, a.shape), 0, 255)
        b = np.clip(b + rng.normal(0, sd, b.shape), 0, 255)
        if rng.random() < 0.3:
            q = int(rng.integers(50, 96))
            enc = lambda im: cv2.imdecode(cv2.imencode(".jpg", im.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED).astype(np.float32)
            a, b = enc(a), enc(b)
        out[i] = np.concatenate([a, b, v], -1)
    t = out / 255
    return torch.from_numpy(t.astype(np.float32)).permute(0, 3, 1, 2).contiguous()


def main():
    name, epochs = sys.argv[1], int(sys.argv[2])
    h, w, width = 160, 90, 16
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    paths = sorted(TR.DATA.glob("s*.npz"))
    old = [p for p in paths if int(p.stem[1:]) not in TR.VAL_SEEDS]
    val = [p for p in paths if int(p.stem[1:]) in TR.VAL_SEEDS]
    extra = []
    for d in filter(None, os.environ.get("EXTRA_DIRS", "").split(":")):
        extra += sorted(Path(d).glob("s*.npz"))
    n_old = int(os.environ.get("OLD_PER_EPOCH", str(max(len(extra), 1))))
    if os.environ.get("SMOKE"):
        old, extra, val, n_old = old[:2], extra[:2], val[:1], 2
    aug2 = os.environ.get("AUG2") == "1"
    init = os.environ.get("INIT")
    cw, pos_weight = TR.class_weights(old + extra, (h, w))
    wk = TB.kind_weights(old + extra, (h, w))
    if init:  # keep the old net's class weights: its calibration (the tracker reads calibrated outputs) stays the same
        m0 = torch.load(TR.OUT / init / "last.pt", map_location="cpu", weights_only=False)["meta"]
        cw, pos_weight, wk = np.array(m0["class_weights"]), float(m0["light_pos_weight"]), np.array(m0["kind_weights"])
    net = MN.MotionNet(width, boundary=True).to(dev)
    if init:
        net.load_state_dict(torch.load(TR.OUT / init / "last.pt", map_location="cpu", weights_only=False)["state"])
    per_epoch = len(extra) + n_old
    steps = epochs * per_epoch * 179 // TR.BATCH
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(os.environ.get("MAX_LR", "5e-4" if init else "2e-3")), total_steps=steps + 10)
    rng = np.random.default_rng(int(os.environ.get("SEED", "0")))
    out = TR.OUT / name
    assert not (out / "last.pt").exists() or os.environ.get("RESUME"), f"{out} exists: new weights get new names"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, width=width, h=h, w=w, boundary=True, class_weights=list(map(float, cw)), light_pos_weight=float(pos_weight),
                kind_weights=list(map(float, wk)), gmac=MN.macs(MN.MotionNet(width, boundary=True), h, w) / 1e9,
                train_scenes=len(old) + len(extra), old_scenes=len(old), extra_dirs=os.environ.get("EXTRA_DIRS", ""), extra_scenes=len(extra),
                old_per_epoch=n_old, aug2=aug2, init=init, flow=False)
    print(json.dumps(meta), flush=True)
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=dev)
    wk_t = torch.as_tensor(wk, dtype=torch.float32, device=dev)
    pw_t = torch.tensor(float(pos_weight), dtype=torch.float32, device=dev)
    vx = [TR.scene_frames(p, (h, w)) for p in val]
    best = -1.0
    for ep in range(epochs):
        net.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        chosen = extra + [old[i] for i in rng.choice(len(old), min(n_old, len(old)), replace=False)]
        order = rng.permutation(len(chosen))
        for c0 in range(0, len(order), TR.CHUNK):
            parts = [TR.scene_frames(chosen[i], (h, w)) for i in order[c0:c0 + TR.CHUNK]]
            X = np.concatenate([p[0] for p in parts]); C = np.concatenate([p[1] for p in parts]); L = np.concatenate([p[2] for p in parts])
            idx = rng.permutation(len(X))
            for b in range(0, len(idx) - TR.BATCH + 1, TR.BATCH):
                j = idx[b:b + TR.BATCH]
                x, c, l = X[j], C[j], L[j]
                if rng.random() < 0.5:
                    x, c, l = x[:, :, ::-1], c[:, :, ::-1], l[:, :, ::-1]
                x, c, l = np.ascontiguousarray(x), np.ascontiguousarray(c), np.ascontiguousarray(l)
                k, o = TB.batch_labels(c, l, x)
                k[c == IGNORE] = 2  # unknown pixels: no outline label from them (their class is ignored below)
                xt = (augment2(x, rng) if aug2 else TR.augment(x, rng)).to(dev)
                ct = torch.from_numpy(c).long().to(dev)
                lt = torch.from_numpy(l).float().to(dev)
                kt = torch.from_numpy(k).long().to(dev)
                ot = torch.from_numpy(o).permute(0, 3, 1, 2).to(dev)
                logits, light, kind, own = net(xt)
                on = kt == 0
                own_n = F.normalize(own, dim=1)
                own_loss = (1 - (own_n * ot).sum(1))[on].mean() if on.any() else own.sum() * 0
                known = (ct != IGNORE).float()
                loss = (F.cross_entropy(logits, ct, weight=cw_t, ignore_index=IGNORE)
                        + (F.binary_cross_entropy_with_logits(light[:, 0], lt, pos_weight=pw_t, reduction="none") * known).sum() / known.sum().clamp(min=1)
                        + F.cross_entropy(kind, kt, weight=wk_t) + own_loss)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched.last_epoch < steps:
                    sched.step()
                loss_sum += loss.item() * len(j)
                seen += len(j)
        # held-out val seeds (as train_boundary.py): outline AP + moving-class AP
        net.eval()
        hp, hn, mp, mn = np.zeros(1000), np.zeros(1000), np.zeros(1000), np.zeros(1000)
        with torch.no_grad():
            for X, C, L in vx:
                for b in range(0, len(X), 32):
                    xs, cs, ls = X[b:b + 32], C[b:b + 32], L[b:b + 32]
                    k, _o = TB.batch_labels(cs, ls, xs)
                    xt = TR.augment(xs, np.random.default_rng(1)).to(dev)
                    logits, light, kind, own = net(xt)
                    p0 = TB.calibrated_kind(kind, wk)[:, 0].cpu().numpy()
                    hp += np.histogram(p0[k == 0], 1000, (0, 1))[0]; hn += np.histogram(p0[k != 0], 1000, (0, 1))[0]
                    p, _ = TR.corrected(logits, light, cw, pos_weight)
                    pm = p[:, 1].cpu().numpy()
                    mp += np.histogram(pm[cs == 1], 1000, (0, 1))[0]; mn += np.histogram(pm[cs != 1], 1000, (0, 1))[0]
        row = dict(epoch=ep, loss=round(loss_sum / max(seen, 1), 4), val_outline_ap=round(TR.ap_hist(hp, hn), 4),
                   val_moving_ap=round(TR.ap_hist(mp, mn), 4), minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(row), flush=True)
        if row["val_outline_ap"] > best:
            best = row["val_outline_ap"]
            torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / "best.pt")
        torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / "last.pt")


if __name__ == "__main__":
    main()
