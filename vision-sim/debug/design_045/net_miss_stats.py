"""Where does the net (Bb) fail the target? (user 2026-11-20) On the 40 evaluation runs (never trained on), every 2nd frame
where the target shows and moves: the share of the target's pixels the net calls moving (miss: < 10%), still pixels within
15 px of it called moving (merge), and the conditions: camera turn (deg/frame), the target's speed in the picture against the
camera-carried frame before (px/frame), its size (px), its plainness (median gradient inside), still things within 15 px.
Usage: python debug/design_045/net_miss_stats.py OUT.jsonl"""
import sys, json
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import motion_net as MN, train_motion_net as TR

ck = torch.load("models/motion_net/Bb/best.pt", map_location="cpu", weights_only=False)
m = ck["meta"]; net = MN.MotionNet(m["width"], boundary=m.get("boundary", False)); net.load_state_dict(ck["state"]); net.eval()
cw, pw = np.array(m["class_weights"]), m["light_pos_weight"]
out = open(sys.argv[1], "w")
for d in ("data/seq039bTF", "data/held039bTF", "data/spd_realU"):
    for p in sorted(Path(d).glob("*.npz")):
        zf = np.load(p); z = {k: zf[k] for k in ("K", "target_geom", "noisy", "seg_id", "seg_type", "gyro_rel", "joint_step", "sensor_normal", "sensor_height")}
        tg = int(z["target_geom"]); H, W = z["noisy"].shape[1:3]; h, w = m["h"], m["w"]
        K = z["K"].copy(); K[:2] *= w / W
        Kf = z["K"]
        for f in range(2, len(z["noisy"]), 2):
            tm = (z["seg_type"][f] == 5) & (z["seg_id"][f] == tg)
            if tm.sum() < 30:
                continue
            now = cv2.resize(z["noisy"][f], (w, h), interpolation=cv2.INTER_AREA); prev = cv2.resize(z["noisy"][f - 1], (w, h), interpolation=cv2.INTER_AREA)
            pc, valid = MN.carried(prev, z["gyro_rel"][f], z["joint_step"][f], z["sensor_normal"][f - 1], z["sensor_height"][f - 1], K)
            with torch.no_grad():
                o = net(MN.inputs(now, pc, valid)); pr, _ = TR.corrected(o[0], o[1], cw, pw)
            mv = cv2.resize((pr[0].argmax(0) == 1).numpy().astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            cover = float((mv & tm).sum() / tm.sum())
            ring = (cv2.dilate(tm.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~tm
            sid = z["seg_id"][f]
            floor_id = int(np.bincount(sid[-5:][sid[-5:] >= 0].ravel()).argmax())  # the floor: what fills the bottom rows
            still_near = ring & (z["seg_type"][f] == 5) & (sid != tg) & (sid >= 0) & (sid != floor_id) & (sid != tg - 1)
            merge = int((mv & still_near).sum())
            # the target's image speed against the camera: its centroid now vs before, carried by the sensors' homography
            tp = (z["seg_type"][f - 1] == 5) & (z["seg_id"][f - 1] == tg)
            spd = None
            if tp.sum() >= 30:
                Hp = Kf @ (z["gyro_rel"][f] + np.outer(z["joint_step"][f], z["sensor_normal"][f - 1]) / max(float(z["sensor_height"][f - 1]), 1e-6)) @ np.linalg.inv(Kf)
                ys, xs = np.nonzero(tp); c0 = np.array([xs.mean(), ys.mean(), 1.0]); c0 = Hp @ c0; c0 = c0[:2] / c0[2]
                ys, xs = np.nonzero(tm); spd = float(np.hypot(xs.mean() - c0[0], ys.mean() - c0[1]))
            turn = float(np.degrees(np.arccos(np.clip((np.trace(z["gyro_rel"][f]) - 1) / 2, -1, 1))))
            g = cv2.cvtColor(z["noisy"][f], cv2.COLOR_RGB2GRAY).astype(np.float32)
            gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
            inner = cv2.erode(tm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            plain = float(np.median(gm[inner])) if inner.any() else None
            out.write(json.dumps(dict(run=p.stem, f=f, cover=round(cover, 3), merge=merge, near_still=int(still_near.sum()), speed=spd and round(spd, 2),
                                      turn=round(turn, 2), area=int(tm.sum()), plain=plain and round(plain, 1))) + "\n")
        out.flush(); print(p.stem, flush=True)
