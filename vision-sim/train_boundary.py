"""Train a MotionNet with the boundary heads (design 043): dense classes + light as before, plus the boundary kind
(balanced by inverse frequency, divided out at use) and the ownership (1 - cos on true outline pixels).

Usage: python train_boundary.py NAME WIDTH H W [EPOCHS]
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import boundary as B
import motion_net as MN
import train_motion_net as TR


def batch_labels(C, L, X):
    kinds, owns = zip(*[B.labels(c, l, x[..., :3]) for c, l, x in zip(C, L, X)])
    return np.stack(kinds), np.stack(owns)


def kind_weights(paths, size_hw):
    counts = np.zeros(MN.N_KIND)
    for p in paths[:: max(1, len(paths) // 10)]:
        X, C, L = TR.scene_frames(p, size_hw)
        k, _ = batch_labels(C[::10], L[::10], X[::10])
        counts += np.bincount(k.ravel(), minlength=MN.N_KIND)
    f = counts / counts.sum()
    w = 1.0 / np.maximum(f, 1e-9)
    return w / (w * f).sum()


def calibrated_kind(kind_logits, wk):
    p = torch.softmax(kind_logits, 1) / torch.as_tensor(wk, dtype=kind_logits.dtype, device=kind_logits.device)[None, :, None, None]
    return p / p.sum(1, keepdim=True)


def main():
    name, width, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 15
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    paths = sorted(TR.DATA.glob("s*.npz"))
    train = [p for p in paths if int(p.stem[1:]) not in TR.VAL_SEEDS]
    if os.environ.get("SEEDS_BELOW"):  # (2026-11-21) e.g. 2000: only the 140 old scenes, as Bb was trained
        train = [p for p in train if int(p.stem[1:]) < int(os.environ["SEEDS_BELOW"])]
    val = [p for p in paths if int(p.stem[1:]) in TR.VAL_SEEDS]
    if os.environ.get("SMOKE"):
        train, val = train[:3], train[3:4]
    cw, pos_weight = TR.class_weights(train, (h, w))
    wk = kind_weights(train, (h, w))
    flow = os.environ.get("FLOW_IN") == "1"  # (user 2026-11-21) residual flow as 2 more input channels
    in_ch = MN.IN_CH + MN.FLOW_CH * flow
    net = MN.MotionNet(width, boundary=True, in_ch=in_ch).to(dev)
    init = os.environ.get("INIT")  # go on from a trained net's weights; new input channels start at zero weight
    if init:
        st = torch.load(TR.OUT / init / "last.pt", map_location="cpu", weights_only=False)["state"]
        w0 = st["stem.0.weight"]
        if w0.shape[1] < in_ch:
            st["stem.0.weight"] = torch.cat([w0, torch.zeros(w0.shape[0], in_ch - w0.shape[1], *w0.shape[2:])], 1)
        net.load_state_dict(st)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * len(train) * 179 // TR.BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(os.environ.get("MAX_LR", "2e-3")), total_steps=steps + 10)
    rng = np.random.default_rng(0)
    out = TR.OUT / name
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, width=width, h=h, w=w, boundary=True, class_weights=cw.tolist(), light_pos_weight=float(pos_weight),
                kind_weights=wk.tolist(), gmac=MN.macs(MN.MotionNet(width, boundary=True, in_ch=in_ch), h, w) / 1e9, train_scenes=len(train),
                flow=flow, init=init)
    print(json.dumps(meta), flush=True)
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=dev)
    wk_t = torch.as_tensor(wk, dtype=torch.float32, device=dev)
    pw_t = torch.tensor(float(pos_weight), dtype=torch.float32, device=dev)
    vx = [TR.scene_frames(p, (h, w)) for p in val]
    best, start = -1.0, 0
    if os.environ.get("RESUME"):
        # go on from the last saved epoch (a session ended mid-training): its weights, the learning-rate schedule
        # fast-forwarded to where it was; the optimiser's moments start again (not saved)
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state"])
        start = ck["epoch"] + 1
        bk = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        best = float(bk["val"]["val_outline_ap"])
        for _ in range(start * (len(train) * 179 // TR.BATCH)):
            sched.step()
        rng = np.random.default_rng(start)
        print(json.dumps(dict(resumed_at_epoch=start, best_ap=best, lr=sched.get_last_lr()[0])), flush=True)
    for ep in range(start, epochs):
        net.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        order = rng.permutation(len(train))
        for c0 in range(0, len(order), TR.CHUNK):
            parts = [TR.scene_frames(train[i], (h, w)) for i in order[c0:c0 + TR.CHUNK]]
            X = np.concatenate([p[0] for p in parts])
            C = np.concatenate([p[1] for p in parts])
            L = np.concatenate([p[2] for p in parts])
            idx = rng.permutation(len(X))
            for b in range(0, len(idx) - TR.BATCH + 1, TR.BATCH):
                j = idx[b:b + TR.BATCH]
                x, c, l = X[j], C[j], L[j]
                if rng.random() < 0.5:
                    x, c, l = x[:, :, ::-1], c[:, :, ::-1], l[:, :, ::-1]
                x, c, l = np.ascontiguousarray(x), np.ascontiguousarray(c), np.ascontiguousarray(l)
                k, o = batch_labels(c, l, x)  # after the mirror: the ownership follows it
                xt = TR.augment(x, rng, colour=os.environ.get("COLOUR_AUG") == "1", flow=flow).to(dev)
                ct = torch.from_numpy(c).long().to(dev)
                lt = torch.from_numpy(l).float().to(dev)
                kt = torch.from_numpy(k).long().to(dev)
                ot = torch.from_numpy(o).permute(0, 3, 1, 2).to(dev)
                logits, light, kind, own = net(xt)
                on = kt == 0
                own_n = F.normalize(own, dim=1)
                own_loss = (1 - (own_n * ot).sum(1))[on].mean() if on.any() else own.sum() * 0
                loss = (F.cross_entropy(logits, ct, weight=cw_t) + F.binary_cross_entropy_with_logits(light[:, 0], lt, pos_weight=pw_t)
                        + F.cross_entropy(kind, kt, weight=wk_t) + own_loss)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched.last_epoch < steps:
                    sched.step()
                loss_sum += loss.item() * len(j)
                seen += len(j)
        # held-out: outline AP, ownership accuracy (< 45 deg), and the fill's IoU on every 4th frame
        net.eval()
        hp, hn = np.zeros(1000), np.zeros(1000)
        good = tot = 0
        fi = fu = 0
        with torch.no_grad():
            for X, C, L in vx:
                for b in range(0, len(X), 32):
                    xs, cs, ls = X[b:b + 32], C[b:b + 32], L[b:b + 32]
                    k, o = batch_labels(cs, ls, xs)
                    xt = TR.augment(xs, np.random.default_rng(1), flow=flow).to(dev)
                    logits, light, kind, own = net(xt)
                    pk = calibrated_kind(kind, wk)
                    p0 = pk[:, 0].cpu().numpy()
                    t0m = k == 0
                    hp += np.histogram(p0[t0m], 1000, (0, 1))[0]
                    hn += np.histogram(p0[~t0m], 1000, (0, 1))[0]
                    on = own.permute(0, 2, 3, 1).cpu().numpy()
                    on = on / np.maximum(np.linalg.norm(on, axis=-1, keepdims=True), 1e-6)
                    cosv = (on * o).sum(-1)[t0m]
                    good += int((cosv > np.cos(np.pi / 4)).sum())
                    tot += int(t0m.sum())
                    # the fill weighs the evidence at equal priors (the balanced output): its votes compare the two sides
                    # of the same boundary, where the prior is the same; calibrated, almost no pixel had log-odds > 0
                    # (Ab epoch 6, 3 held-out scenes: fill IoU 0.28 calibrated -> 0.42 balanced)
                    qk = torch.softmax(kind, 1)
                    q0 = qk[:, 0].cpu().numpy()
                    seeds = (qk.argmax(1) == 0).cpu().numpy()
                    lo = np.log(np.clip(q0, 1e-6, 1) / np.clip(1 - q0, 1e-6, 1))
                    for i in range(0, len(xs), 4):
                        f = B.fill(xs[i, ..., :3], lo[i], on[i], seeds[i])
                        t = cs[i] == 1
                        fi += int((f & t).sum())
                        fu += int((f | t).sum())
        ap = TR.ap_hist(hp, hn)
        row = dict(epoch=ep, loss=round(loss_sum / max(seen, 1), 4), val_outline_ap=round(ap, 4), val_own_acc=round(good / max(tot, 1), 4),
                   val_fill_iou=round(fi / max(fu, 1), 4), minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(row), flush=True)
        if ap > best:
            best = ap
            torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / "best.pt")
        torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / "last.pt")


if __name__ == "__main__":
    main()
