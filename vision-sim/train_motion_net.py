"""Train one MotionNet of the family (design 042) on datagen.py's scenes (labels from the truth).

Class balance: the classes are weighted by the inverse of their pixel frequency (a moving solid is ~0.5 % of the
picture), so the rare class is learnt; at use the weights are divided out of the softmax again (p_c ~ q_c / w_c), so
its output stays a calibrated probability. The movers' light likewise (BCE with pos_weight = negatives / positives;
logit - log(pos_weight) at use).

Memory: scenes are taken a few at a time (CHUNK), their frames shuffled together. Seeds 1140-1149 are held out to
watch the training (not the evaluation: that is eval_motion_net.py on the 40 runs never used here).

Usage: python train_motion_net.py NAME WIDTH H W [EPOCHS]     e.g.  A 8 160 90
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

import datagen as DG
import motion_net as MN

DATA = Path(__file__).parent / "data/datagen"
OUT = Path(__file__).parent / "models/motion_net"
CHUNK = 6  # scenes in memory at once (a memory knob)
BATCH = 16
NOISE_HALF = 1.5  # the camera's pixel noise (3) after area-averaging to half size
VAL_SEEDS = set(range(1140, 1150))


def scene_frames(path, size_hw):
    """All (input, class, light) of one scene at the net's size; the frame before carried by the sensors' step."""
    z = np.load(path)
    rgb, lab = z["rgb"], z["label"]
    K = z["K_half"].copy()
    h, w = size_hw
    if (h, w) != rgb.shape[1:3]:
        s = w / rgb.shape[2]
        K[:2] *= s
    xs, cs, ls = [], [], []
    for f in range(1, len(rgb)):
        now, prev = rgb[f], rgb[f - 1]
        l = lab[f]
        if (h, w) != now.shape[:2]:
            now = cv2.resize(now, (w, h), interpolation=cv2.INTER_AREA)
            prev = cv2.resize(prev, (w, h), interpolation=cv2.INTER_AREA)
            l = DG._half_label(l)
        pc, valid = MN.carried(prev, z["rel"][f], z["step"][f], z["normal"][f - 1], z["height"][f - 1], K)
        xs.append(np.concatenate([now, pc, valid[..., None].astype(np.uint8) * 255], -1))
        cs.append(l & 7)
        ls.append((l >> 3) & 1)
    return np.stack(xs), np.stack(cs), np.stack(ls)


def augment(x, rng, colour=False, flow=False):
    """uint8 (n, h, w, 7) -> float tensor: noise on both pictures (each its own), brightness / contrast (a little apart
    between the two: auto exposure), mirror.
    colour (user 2026-11-20): the same random colour change on both pictures - the channels in a random order, a colour
    cast (gain per channel 0.8-1.2), 1 in 5 gray: motion is colour-blind (Bb called a red box on grey tiles 'floor' -
    the training floors' red-brown woods - and missed it in 55% of walker_on_tile's frames)."""
    x = x.astype(np.float32)
    n = len(x)
    if colour:
        for i in range(n):
            perm = rng.permutation(3)
            cast = rng.uniform(0.8, 1.2, 3).astype(np.float32)
            gray = rng.random() < 0.2  # both pictures alike
            for a in (0, 3):
                pic = x[i, ..., a:a + 3][..., perm] * cast
                if gray:
                    pic = np.repeat((pic * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1, keepdims=True), 3, -1)
                x[i, ..., a:a + 3] = pic
    gain = rng.uniform(0.8, 1.2, (n, 1, 1, 1))
    x[..., 0:3] = x[..., 0:3] * gain + rng.normal(0, NOISE_HALF, x[..., 0:3].shape)
    x[..., 3:6] = x[..., 3:6] * gain * rng.uniform(0.97, 1.03, (n, 1, 1, 1)) + rng.normal(0, NOISE_HALF, x[..., 3:6].shape)
    x[..., :6] = np.clip(x[..., :6], 0, 255)
    t = x / 255
    if flow:  # (user 2026-11-21) the residual flow, measured on the noisy pictures as on the robot
        fl = np.stack([MN.residual_flow(x[i, ..., 0:3].astype(np.uint8), x[i, ..., 3:6].astype(np.uint8), x[i, ..., 6] > 127)
                       for i in range(n)])
        t = np.concatenate([t, fl], -1)
    return torch.from_numpy(t.astype(np.float32)).permute(0, 3, 1, 2).contiguous()


def class_weights(paths, size_hw):
    counts, light = np.zeros(MN.N_CLASS), np.zeros(2)
    for p in paths[:: max(1, len(paths) // 20)]:
        lab = np.load(p)["label"]
        counts += np.bincount((lab & 7).ravel(), minlength=MN.N_CLASS)[: MN.N_CLASS]
        light += np.bincount(((lab >> 3) & 1).ravel(), minlength=2)
    f = counts / counts.sum()
    seen = counts > 0
    w = np.ones(MN.N_CLASS)
    w[seen] = 1.0 / f[seen]  # a class never seen (the robot's own body, mostly) is left at 1: nothing to balance
    w = w / (w * f).sum()  # the mean weight over pixels is 1
    return w, light[0] / max(light[1], 1)


def ap_hist(pos, neg):
    """Average precision from histograms of the score over positives / negatives (bins high to low): threshold-free."""
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    prec = tp / np.maximum(tp + fp, 1)
    dr = np.diff(np.r_[0, tp]) / max(tp[-1], 1)
    return float((prec * dr).sum())


def iou(pred, truth):
    i, u = (pred & truth).sum(), (pred | truth).sum()
    return float(i / u) if u else float("nan")


def corrected(logits, light_logit, w, pos_weight):
    """Divide the training weights out again: calibrated probabilities."""
    p = torch.softmax(logits, 1) / torch.as_tensor(w, dtype=logits.dtype, device=logits.device)[None, :, None, None]
    p = p / p.sum(1, keepdim=True)
    return p, torch.sigmoid(light_logit - float(np.log(pos_weight)))


def main():
    name, width, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 15
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    paths = sorted(DATA.glob("s*.npz"))
    train = [p for p in paths if int(p.stem[1:]) not in VAL_SEEDS]
    val = [p for p in paths if int(p.stem[1:]) in VAL_SEEDS]
    if os.environ.get("SMOKE"):  # a quick check of the pipeline on a few scenes
        train, val = train[:3], train[3:4]
    cw, pos_weight = class_weights(train, (h, w))
    net = MN.MotionNet(width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * len(train) * 179 // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps + 10)
    rng = np.random.default_rng(0)
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, width=width, h=h, w=w, class_weights=cw.tolist(), light_pos_weight=float(pos_weight),
                gmac=MN.macs(MN.MotionNet(width), h, w) / 1e9, train_scenes=len(train), val_seeds=sorted(VAL_SEEDS))
    print(json.dumps(meta), flush=True)
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=dev)
    vx = [scene_frames(p, (h, w)) for p in val]
    best = -1.0
    for ep in range(epochs):
        net.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        order = rng.permutation(len(train))
        for c0 in range(0, len(order), CHUNK):
            parts = [scene_frames(train[i], (h, w)) for i in order[c0:c0 + CHUNK]]
            X = np.concatenate([p[0] for p in parts])
            C = np.concatenate([p[1] for p in parts])
            L = np.concatenate([p[2] for p in parts])
            idx = rng.permutation(len(X))
            for b in range(0, len(idx) - BATCH + 1, BATCH):
                j = idx[b:b + BATCH]
                x, c, l = X[j], C[j], L[j]
                if rng.random() < 0.5:
                    x, c, l = x[:, :, ::-1], c[:, :, ::-1], l[:, :, ::-1]
                xt = augment(np.ascontiguousarray(x), rng).to(dev)
                ct = torch.from_numpy(np.ascontiguousarray(c)).long().to(dev)
                lt = torch.from_numpy(np.ascontiguousarray(l)).float().to(dev)
                logits, light = net(xt)
                loss = F.cross_entropy(logits, ct, weight=cw_t) + F.binary_cross_entropy_with_logits(
                    light[:, 0], lt, pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32, device=dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched.last_epoch < steps:
                    sched.step()
                loss_sum += loss.item() * len(j)
                seen += len(j)
        # held-out scenes: moving solid IoU and light IoU with the calibrated outputs (argmax / > 1/2)
        net.eval()
        mi, mr, li = [], [], []
        hp, hn = np.zeros(1000), np.zeros(1000)
        with torch.no_grad():
            for X, C, L in vx:
                for b in range(0, len(X), 32):
                    xt = augment(X[b:b + 32], np.random.default_rng(1)).to(dev)
                    logits, light = net(xt)
                    p, pl = corrected(logits, light, cw, pos_weight)
                    t = C[b:b + 32] == 1
                    pm = p[:, 1].cpu().numpy()
                    hp += np.histogram(pm[t], 1000, (0, 1))[0]
                    hn += np.histogram(pm[~t], 1000, (0, 1))[0]
                    pred = p.argmax(1).cpu().numpy() == 1
                    raw = logits.argmax(1).cpu().numpy() == 1
                    mi.append(((pred & t).sum(), (pred | t).sum()))
                    mr.append(((raw & t).sum(), (raw | t).sum()))
                    lp = (pl[:, 0] > 0.5).cpu().numpy()
                    li.append(((lp & (L[b:b + 32] == 1)).sum(), (lp | (L[b:b + 32] == 1)).sum()))
        m_iou = sum(a for a, _ in mi) / max(1, sum(b for _, b in mi))
        r_iou = sum(a for a, _ in mr) / max(1, sum(b for _, b in mr))
        l_iou = sum(a for a, _ in li) / max(1, sum(b for _, b in li))
        m_ap = ap_hist(hp, hn)
        row = dict(epoch=ep, loss=round(loss_sum / max(seen, 1), 4), val_moving_ap=round(m_ap, 4), val_moving_iou=round(float(m_iou), 4),
                   val_moving_iou_raw=round(float(r_iou), 4), val_light_iou=round(float(l_iou), 4),
                   minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(row), flush=True)
        if m_ap > best:  # threshold-free (the IoU of a decision swings with where the decision falls)
            best = m_ap
            torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / "best.pt")
        torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / "last.pt")


if __name__ == "__main__":
    main()
