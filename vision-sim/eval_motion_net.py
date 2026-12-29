"""Score a trained MotionNet against the truth on the 40 evaluation runs (never used for training; design 042).

Per run, over frames where the target shows: moving-solid average precision (threshold-free, the main figure), IoU of
the equal-prior decision (argmax of the balanced output) and of the calibrated one, precision, recall (calibrated); light taken for a mover: of the pixels called moving, the share that is the target's shadow
or reflection (pixels other than the target that change by > Z(alpha) sqrt(2) noise between the run's render and its
render without the target).

Usage: python eval_motion_net.py MODEL_NAME [best|last]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import datagen as DG
import motion_net as MN
import train_motion_net as TR
import boundary as B

ROOT = Path(__file__).parent
SETS = {"seq": "data/seq039bTF", "held": "data/held039bTF", "real": "data/spd_realU"}
GEOM = 5  # mujoco.mjtObj.mjOBJ_GEOM


def run(net, meta, path, dev):
    zf = np.load(path)
    z = {k: zf[k] for k in ("K", "target_geom", "noisy", "clean", "no_target", "seg_id", "seg_type", "gyro_rel", "joint_step",
                            "sensor_normal", "sensor_height")}  # each read once (an npz re-reads a whole array per access)
    h, w = meta["h"], meta["w"]
    K = z["K"].copy()
    K[:2] *= w / z["noisy"].shape[2]
    tg = int(z["target_geom"])
    cw, pw = np.array(meta["class_weights"]), meta["light_pos_weight"]
    I = U = TP = P = T = light_called = 0
    Ir = Ur = 0
    If = Uf = Pf = TPf = light_f = 0
    Ib = Ub = Pb = TPb = light_b = 0
    fill_ms = []
    refine_ms = []
    hp, hn = np.zeros(1000), np.zeros(1000)
    for f in range(1, len(z["noisy"])):
        seg_ok = z["seg_type"][f] == GEOM
        # the target, and the rival only where it moves (rival_on_wood); elsewhere it is parked, still, far off
        movers = [tg, tg - 1] if "rival" in Path(path).stem else [tg]
        moving = seg_ok & np.isin(z["seg_id"][f], movers)
        if not moving.any():
            continue
        now = cv2.resize(z["noisy"][f], (w, h), interpolation=cv2.INTER_AREA)
        prev = cv2.resize(z["noisy"][f - 1], (w, h), interpolation=cv2.INTER_AREA)
        pc, valid = MN.carried(prev, z["gyro_rel"][f], z["joint_step"][f], z["sensor_normal"][f - 1], z["sensor_height"][f - 1], K)
        x = MN.inputs(now, pc, valid).to(dev)
        with torch.no_grad():
            outs = net(x)
            logits, light = outs[0], outs[1]
            p, _ = TR.corrected(logits, light, cw, pw)  # _: the calibrated p(light)
        pred = (p.argmax(1)[0] == 1).cpu().numpy()
        raw = (logits.argmax(1)[0] == 1).cpu().numpy()
        pm = p[0, 1].cpu().numpy()
        truth = cv2.resize(moving.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0  # half-covered counts
        diff = np.abs(z["clean"][f].astype(np.float32) - z["no_target"][f].astype(np.float32)).max(-1) > DG.LIGHT_DIFF
        light_t = cv2.resize((diff & ~moving).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        # the colour-region refinement (user 2026-11-17), at the picture's half size
        import time as _t
        half = cv2.resize(z["noisy"][f], (z["noisy"].shape[2] // 2, z["noisy"].shape[1] // 2), interpolation=cv2.INTER_AREA)
        hs = (half.shape[1], half.shape[0])
        qm = cv2.resize(torch.softmax(logits, 1)[0, 1].cpu().numpy(), hs, interpolation=cv2.INTER_LINEAR)
        pl = cv2.resize(_[0, 0].cpu().numpy(), hs, interpolation=cv2.INTER_LINEAR)
        dec = cv2.resize(pred.astype(np.uint8), hs, interpolation=cv2.INTER_NEAREST) > 0
        t0 = _t.perf_counter()
        pf = cv2.resize(p[0, 2].cpu().numpy(), hs, interpolation=cv2.INTER_LINEAR)
        ref = MN.refine(half, qm, pl, dec)  # (the p_floor rule: walker 0.66 -> 0.58, not adopted)
        refine_ms.append((_t.perf_counter() - t0) * 1000)
        ref = cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        If += (ref & truth).sum()
        Uf += (ref | truth).sum()
        TPf += (ref & truth).sum()
        Pf += ref.sum()
        light_f += (ref & light_t & ~truth).sum()
        if len(outs) == 4:  # design 043: the outline's votes fill colour regions (equal-prior evidence)
            qk = torch.softmax(outs[2], 1)[0].cpu().numpy()
            q0 = cv2.resize(qk[0], hs, interpolation=cv2.INTER_LINEAR)
            seeds = cv2.resize((qk.argmax(0) == 0).astype(np.uint8), hs, interpolation=cv2.INTER_NEAREST) > 0
            ow = outs[3][0].cpu().numpy()
            ow = np.stack([cv2.resize(ow[0], hs, interpolation=cv2.INTER_LINEAR), cv2.resize(ow[1], hs, interpolation=cv2.INTER_LINEAR)], -1)
            lo = np.log(np.clip(q0, 1e-6, 1) / np.clip(1 - q0, 1e-6, 1))
            t0 = _t.perf_counter()
            bf = B.fill(half, lo, ow, seeds)
            fill_ms.append((_t.perf_counter() - t0) * 1000)
            bf = cv2.resize(bf.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
            Ib += (bf & truth).sum()
            Ub += (bf | truth).sum()
            TPb += (bf & truth).sum()
            Pb += bf.sum()
            light_b += (bf & light_t & ~truth).sum()
        hp += np.histogram(pm[truth], 1000, (0, 1))[0]
        hn += np.histogram(pm[~truth], 1000, (0, 1))[0]
        Ir += (raw & truth).sum()
        Ur += (raw | truth).sum()
        I += (pred & truth).sum()
        U += (pred | truth).sum()
        TP += (pred & truth).sum()
        P += pred.sum()
        T += truth.sum()
        light_called += (pred & light_t & ~truth).sum()
    return dict(ap=TR.ap_hist(hp, hn), iou_raw=Ir / max(Ur, 1), iou=I / max(U, 1), precision=TP / max(P, 1), recall=TP / max(T, 1),
                light_share=light_called / max(P, 1), ref_iou=If / max(Uf, 1), ref_precision=TPf / max(Pf, 1), ref_recall=TPf / max(T, 1),
                ref_light_share=light_f / max(Pf, 1), refine_ms=float(np.median(refine_ms)) if refine_ms else 0.0,
                fill_iou=Ib / max(Ub, 1), fill_precision=TPb / max(Pb, 1), fill_recall=TPb / max(T, 1), fill_light_share=light_b / max(Pb, 1),
                fill_ms=float(np.median(fill_ms)) if fill_ms else 0.0)


def main():
    name = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "best"
    ck = torch.load(ROOT / f"models/motion_net/{name}/{which}.pt", map_location="cpu", weights_only=False)
    meta = ck["meta"]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = MN.MotionNet(meta["width"], boundary=meta.get("boundary", False)).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    out = {}
    for k, d in SETS.items():
        rows = {}
        for p in sorted((ROOT / d).glob("*.npz")):
            rows[p.stem] = {a: round(float(b), 3) for a, b in run(net, meta, p, dev).items()}
            print(k, p.stem, rows[p.stem], flush=True)
        mean = {a: round(float(np.mean([r[a] for r in rows.values()])), 3) for a in ("ap", "iou_raw", "iou", "precision", "recall", "light_share", "ref_iou", "ref_precision", "ref_recall", "ref_light_share", "refine_ms", "fill_iou", "fill_precision", "fill_recall", "fill_light_share", "fill_ms")}
        print(k, "MEAN", mean, flush=True)
        out[k] = dict(runs=rows, mean=mean)
    (ROOT / f"models/motion_net/{name}/eval_{which}.json").write_text(json.dumps(dict(meta=meta, epoch=ck["epoch"], sets=out), indent=1))


if __name__ == "__main__":
    main()
