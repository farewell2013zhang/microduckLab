"""t3/check/leak.py RUN.jsonl ...: did the mover's ToF points reach the SLAM?
1) per frame: logged SLAM hits (post filter, "tofz.zh") that lie on the mover's box (truth, 0.45 x 0.2 m + 5 cm) and
   > 10 cm from any truth static obstacle; split by follow state (on/locked/obs) to see why they passed the filter.
2) final SLAM grid (.slam.grid, house frame -> world by .h2w): obstacle cells > 10 cm from truth occupancy, and the
   share of them within 0.25 m of the mover's path. Draws RUN_leak.png (grey truth, red false obstacle cells near the
   mover path, blue other false cells, orange mover path).
"""
import sys, json, math
from collections import Counter
from pathlib import Path
import numpy as np, cv2

D53 = Path("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053")
T = np.load(D53 / "truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
dist_occ = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * tres


def d_occ(x, y):
    i, j = int((x - tx0) / tres), int((y - ty0) / tres)
    if 0 <= j < occ.shape[0] and 0 <= i < occ.shape[1]:
        return dist_occ[j, i]
    return 0.0


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def comp(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return [p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1]]


OUT = Path(__file__).parent
for run in sys.argv[1:]:
    tag = Path(run).name[:-6]
    R = [json.loads(l) for l in open(run) if l.startswith('{"')]
    R = [f for f in R if "sim_t" in f]
    reasons = Counter(); npts = 0; nfr = 0
    path = []
    prev_yaw = None
    for k, f in enumerate(R):
        fo = f.get("follow")
        if not fo or not fo.get("mover_w"):
            continue
        m = fo["mover_w"]; path.append(m)
        tz = f.get("tofz"); tr = f["truth"]
        if not tz or math.hypot(m[0] - tr[0], m[1] - tr[1]) > 2.5:
            continue
        # mover heading: direction of its motion (box long axis)
        if k > 0 and R[k - 1].get("follow") and R[k - 1]["follow"].get("mover_w"):
            q = R[k - 1]["follow"]["mover_w"]
            if math.hypot(m[0] - q[0], m[1] - q[1]) > 1e-4:
                prev_yaw = math.atan2(m[1] - q[1], m[0] - q[0])
        yaw = prev_yaw or 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        n = 0
        for p in tz.get("zh", []):
            w = comp(tr, p)
            dx, dy = w[0] - m[0], w[1] - m[1]
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if abs(lx) < 0.275 and abs(ly) < 0.15 and d_occ(*w) > 0.10:
                n += 1
        if n:
            nfr += 1; npts += n
            st = "off" if not fo["on"] else ("obs" if fo.get("obs") else ("locked_unseen" if fo["locked"] else "unlocked"))
            sp = fo.get("est", {}) or {}
            if fo["on"] and sp and sp.get("spread", 9) >= 1.5:
                st += "+spread>=1.5"
            reasons[st] += n
    print(f"== {tag}: post-filter SLAM hits on the mover box (>10 cm off truth walls): {npts} points in {nfr} frames; by state " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    import os
    if not path and os.environ.get("PATHRUN"):  # control run: use another run's mover path
        path = [json.loads(l)["movables"]["mover_geom"] for l in open(os.environ["PATHRUN"])]
    # final grid
    b = open(run + ".slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
    g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
    hx, hy, hd = [float(v) for v in open(run[:-6] + ".h2w").read().split(",")]
    ch, sh = math.cos(math.radians(hd)), math.sin(math.radians(hd))
    jj, ii = np.nonzero(g == 1)
    X = h["x0"] + (ii + 0.5) * h["res"]; Y = h["y0"] + (jj + 0.5) * h["res"]
    WX, WY = hx + ch * X - sh * Y, hy + sh * X + ch * Y
    false = np.array([d_occ(x, y) > 0.10 for x, y in zip(WX, WY)])
    P = np.array(path[::5]) if path else np.zeros((0, 2))
    near = np.zeros(len(WX), bool)
    if len(P):
        for k in range(len(WX)):
            if false[k]:
                near[k] = np.min(np.hypot(P[:, 0] - WX[k], P[:, 1] - WY[k])) < 0.25
    # movables (obj_/ball_) start positions: a false cell there is a real object, not counted as mover
    print(f"   final SLAM grid: obstacle cells {len(WX)}, > 10 cm off truth occupancy {false.sum()}, of which within 0.25 m of the mover path {near.sum()}")
    S = 80; im = np.full((int(7.2 * S), int(9.2 * S), 3), 255, np.uint8); X0, Y1 = -4.6, 3.6
    Pp = lambda x, y: (int((x - X0) * S), int((Y1 - y) * S))
    py, px = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    tj = np.clip(((Y1 - py / S - ty0) / tres).astype(int), 0, occ.shape[0] - 1); ti = np.clip(((X0 + px / S - tx0) / tres).astype(int), 0, occ.shape[1] - 1)
    im[occ[tj, ti]] = (200, 200, 200)
    for a, c2 in zip(path[:-1:3], path[3::3]):
        cv2.line(im, Pp(*a), Pp(*c2), (0, 170, 255), 1)
    for k in range(len(WX)):
        col = (0, 0, 220) if near[k] else ((220, 120, 0) if false[k] else (80, 80, 80))
        cv2.circle(im, Pp(WX[k], WY[k]), 2, col, -1)
    cv2.putText(im, f"{tag}: SLAM obstacle cells: dark = on truth, red = false near mover path, blue = other false; mover orange", (5, 15), 0, 0.42, (0, 0, 0), 1)
    p = OUT / f"{tag}_leak.png"; cv2.imwrite(str(p), im); print("   image", p)
