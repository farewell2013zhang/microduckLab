"""t6s/mapdrop_eval.py RUN.jsonl ...: the local-map snapshots at the end of each goal (RUN.jsonl.mapN, odometry frame)
against truth, put into the truth frame with the odometry->truth transform of that goal's last frame: Drop cells on the
stairwell (true), Drop cells on plain floor >= 10 cm from the stairwell and >= 10 cm from walls/furniture (false
drops; cells near walls are left out: a beam under furniture reads 'no floor' legitimately), Free cells >= 5 cm inside
the stairwell (the fall mechanism), cells within RAD 1.5 m of the robot only, summed over the run's snapshots (a cell counts once per snapshot)."""
import sys, json, math, glob, os
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"].astype(bool); drop = T["drop"].astype(bool); r0 = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r0), int((3.9 - x0) / r0); j0, j1 = int((-2.9 - y0) / r0), int((2.9 - y0) / r0)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
INTO = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) * r0
TO_D = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r0
TO_O = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * r0
RES, SIDE = 0.05, 200
RAD = 1.5  # only cells within this of the robot at the snapshot (older, farther cells carry odometry drift)
for run in sys.argv[1:]:
    last = {}
    for l in open(run):
        try: q = json.loads(l)
        except Exception: continue
        if q.get("truth") and q.get("odom") and "goal" in q: last[q["goal"]] = (q["odom"], q["truth"])
    tp = fp = fh = fh10 = nsnap = 0
    for f in sorted(glob.glob(run + ".map[0-9]*")):
        if f.endswith(".org"): continue
        gi = int(f.rsplit(".map", 1)[1])
        if gi not in last or not os.path.exists(f + ".org"): continue
        org = [int(v) for v in open(f + ".org").read().split()]
        cells = np.frombuffer(open(f, "rb").read(), np.uint8).reshape(SIDE, SIDE)
        (ox, oy, oth), (X, Y, TH) = last[gi]
        a = TH - oth; ca, sa = math.cos(a), math.sin(a)
        jj, ii = np.nonzero((cells == 3) | (cells == 1))
        cx = org[0] * RES + ii * RES - SIDE * RES / 2 + RES / 2; cy = org[1] * RES + jj * RES - SIDE * RES / 2 + RES / 2
        near = np.hypot(cx - ox, cy - oy) <= RAD
        jj, ii, cx, cy = jj[near], ii[near], cx[near], cy[near]
        wx = X + ca * (cx - ox) - sa * (cy - oy); wy = Y + sa * (cx - ox) + ca * (cy - oy)
        tj = np.clip(((wy - y0) / r0).astype(int), 0, m.shape[0] - 1); ti = np.clip(((wx - x0) / r0).astype(int), 0, m.shape[1] - 1)
        v = cells[jj, ii]
        tp += int(((v == 3) & m[tj, ti]).sum())
        fp += int(((v == 3) & ~m[tj, ti] & (TO_D[tj, ti] >= 0.10) & (TO_O[tj, ti] >= 0.10)).sum())
        fh += int(((v == 1) & (INTO[tj, ti] >= 0.05)).sum())
        fh10 += int(((v == 1) & (INTO[tj, ti] >= 0.10)).sum())
        nsnap += 1
    print(f"{os.path.basename(run):24s} snapshots {nsnap:3d}: drop cells on the stairwell {tp:5d}, false drops on open floor {fp:5d}, Free cells inside the stairwell (>= 5 / >= 10 cm in) {fh:5d} / {fh10:5d}")
