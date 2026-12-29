"""Design 044 (user 2026-11-18): the outline from colour edges around the net's target - add the colour regions the
net's evidence calls moving (refine) AND drop the net's pixels lying in colour regions whose own border evidence
(inside the window) calls them still. Offline check on recorded frames: IoU with the truth of
  net (the net's mask on the target's blobs), add (refine: union), trim (add + drop still regions), per edge detector.
python debug/design_044/trim_test.py NPZ f1,f2,...
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import boundary as B  # noqa: E402
import motion_evidence as ME  # noqa: E402
import motion_net as MN  # noqa: E402


def edges_sobel(rgb):
    level, med = ME.chi2_level(ME.ALPHA, 6), ME.chi2_level(0.5, 6)
    win = rgb.astype(np.float32)
    g2 = sum(cv2.Sobel(win[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(win[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))
    return g2 > max(float(np.median(g2)) / med, 1e-3) * level


def outline(rgb, q, light, decided, edge_fn, trim):
    """around `decided` (the target's net pixels): colour regions between edges; each region's border mean log-odds
    of q; taken: > 0, not light, not reaching the window's edge; still: <= 0 with border pixels in the window.
    -> decided | taken (add), and with trim: minus the still regions' pixels (kept: 1 px next to what stays)."""
    edge = edge_fn(rgb)
    m, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
    lo = np.log(np.clip(q, 1e-4, 1 - 1e-4) / np.clip(1 - q, 1e-4, 1))
    pr = np.pad(reg, 1, mode="edge")
    border = (reg > 0) & ((pr[:-2, 1:-1] != reg) | (pr[2:, 1:-1] != reg) | (pr[1:-1, :-2] != reg) | (pr[1:-1, 2:] != reg))
    cnt = np.bincount(reg[border], minlength=m).astype(float)
    mean_lo = np.bincount(reg[border], lo[border], m) / np.maximum(cnt, 1)
    size = np.bincount(reg.ravel(), minlength=m)
    lt = np.bincount(reg.ravel(), light.ravel(), m) / np.maximum(size, 1)
    touch = np.zeros(m, bool)
    for e in (reg[0, :], reg[-1, :], reg[:, 0], reg[:, -1]):
        touch[np.unique(e)] = True
    taken = (mean_lo > 0) & (lt <= 0.5) & ~touch & (cnt > 0)
    taken[0] = False
    # only regions meeting the target's net pixels
    meet = np.zeros(m, bool)
    meet[np.unique(reg[decided])] = True
    taken &= meet
    tk = np.isin(reg, np.nonzero(taken)[0])
    add = decided | (cv2.dilate(tk.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if not trim:
        return add
    still = (mean_lo <= 0) & (cnt > 0) & ~taken
    # a region holding most of the target's net pixels is not a fringe: its colour edge to the target has a gap (a red
    # ball against a dark red wall, one region): mixed, unknown - kept (room_wood_ball f61: trimmed away whole)
    share = np.bincount(reg[decided], minlength=m) / max(int(decided.sum()), 1)
    still &= share < 0.5
    still[0] = False
    st = np.isin(reg, np.nonzero(still)[0])
    core = (decided & ~st & ~edge) | tk
    return (cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & add & ~st


def main():
    z = np.load(sys.argv[1])
    frames = [int(a) for a in sys.argv[2].split(",")]
    r = MN.Runner("Bb")
    tg = int(z["target_geom"])
    names = ["net", "add_sobel", "trim_sobel", "add_canny", "trim_canny"]
    acc = {k: [0, 0] for k in names}
    for f in frames:
        o = r(z["noisy"][f], z["noisy"][f - 1], z["gyro_rel"][f], z["joint_step"][f], z["sensor_normal"][f - 1], z["sensor_height"][f - 1], z["K"])
        truth = z["target_alone"][f].astype(bool)
        n, lab = cv2.connectedComponents(o["mask"].astype(np.uint8), connectivity=8)
        ids = np.unique(lab[truth & (lab > 0)])
        if len(ids) == 0:
            continue
        dec = np.isin(lab, ids)  # the target's blobs (as the tracker takes them)
        bx, by, bw, bh = cv2.boundingRect(dec.astype(np.uint8))
        H, W = dec.shape
        pad = 2 * max(bw, bh) + 2
        x0, y0, x1, y1 = max(0, bx - pad), max(0, by - pad), min(W, bx + bw + pad), min(H, by + bh + pad)
        q = cv2.resize(o["q_lo"], (W, H), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
        lt = cv2.resize(o["light_lo"], (W, H), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
        rgb = np.ascontiguousarray(z["noisy"][f][y0:y1, x0:x1])
        d = dec[y0:y1, x0:x1]
        t = truth[y0:y1, x0:x1]
        outs = {"net": d,
                "add_sobel": outline(rgb, q, lt, d, edges_sobel, False), "trim_sobel": outline(rgb, q, lt, d, edges_sobel, True),
                "add_canny": outline(rgb, q, lt, d, B.colour_edges, False), "trim_canny": outline(rgb, q, lt, d, B.colour_edges, True)}
        row = []
        for k in names:
            i, u = int((outs[k] & t).sum()), int((outs[k] | t).sum())
            acc[k][0] += i
            acc[k][1] += u
            row.append(f"{k} {i / max(u, 1):.2f}")
        print(f"f{f}", " ".join(row))
    print("ALL", " ".join(f"{k} {a[0] / max(a[1], 1):.3f}" for k, a in acc.items()))


if __name__ == "__main__":
    main()
