"""falls_snap.py RUN.jsonl: the last local-map snapshot written before the fall (RUN.mapN, end of goal N, odometry
frame, 0 unknown 1 free 2 obstacle 3 drop 4 clear; main.rs:2086-2090), moved into the world with the final frame's
odom->truth transform: cells of each kind on the truth stairwell, and drop cells within 0.5 m of the fall point."""
import sys, json, math, glob, numpy as np
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"]; r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
run = sys.argv[1]
last = None
for l in open(run):
    try: q = json.loads(l)
    except Exception: continue
    if "truth" in q: last = q
snaps = sorted(glob.glob(run + ".map[0-9]*"), key=lambda s: int(s.split(".map")[1].split(".")[0]))
snaps = [s for s in snaps if not s.endswith(".org")]
s = snaps[-1]; org = [int(v) for v in open(s + ".org").read().split()]
a = np.frombuffer(open(s, "rb").read(), np.uint8).reshape(200, 200)
od, tr = last["odom"], last["truth"]; dth = tr[2] - od[2]; c, sn = math.cos(dth), math.sin(dth)
cnt = {}; nd = 0
for j in range(200):
    for i in range(200):
        v = int(a[j, i])
        if v == 0: continue
        ox, oy = (i + org[0] + 0.5) * 0.05 - 5.0, (j + org[1] + 0.5) * 0.05 - 5.0
        dx, dy = ox - od[0], oy - od[1]
        wx, wy = tr[0] + c * dx - sn * dy, tr[1] + sn * dx + c * dy
        ii, jj = int((wx - x0) / r), int((wy - y0) / r)
        if 0 <= jj < m.shape[0] and 0 <= ii < m.shape[1] and m[jj, ii]: cnt[v] = cnt.get(v, 0) + 1
        if v == 3 and math.hypot(wx - tr[0], wy - tr[1]) < 0.5: nd += 1
names = {1: "free", 2: "obstacle", 3: "drop", 4: "clear"}
print(f"{run.split('/')[-1]}: snapshot {s.split('/')[-1]} (end of the previous goal); cells on the truth stairwell: { {names[k]: v for k, v in cnt.items()} }; drop cells within 0.5 m of the fall point {nd}")
