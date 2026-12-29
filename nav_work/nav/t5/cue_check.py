"""t5/cue_check.py RUN.jsonl: each ToF cue frame (follow.t5.cue, odometry) carried to world with the frame's truth /
odometry pair; distance to the mover truth. Prints per distinct cue (0.4 m) the first time, count, min/median distance."""
import sys, json, math
import numpy as np
def rel(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]; c, s = math.cos(p[2]), math.sin(p[2]); return [c * dx + s * dy, -s * dx + c * dy]
cues = []
for l in open(sys.argv[1]):
    f = json.loads(l); fo = f.get("follow") or {}; t5 = fo.get("t5") or {}
    if t5.get("cue") and fo.get("mover_w"):
        b = rel(f["odom"], t5["cue"]); tr = f["truth"]; c, s = math.cos(tr[2]), math.sin(tr[2])
        w = [tr[0] + c * b[0] - s * b[1], tr[1] + s * b[0] + c * b[1]]; m = fo["mover_w"]
        cues.append((f["t"], w, math.hypot(w[0] - m[0], w[1] - m[1])))
groups = []
for t, w, d in cues:
    g = next((g for g in groups if math.hypot(g["w"][0] - w[0], g["w"][1] - w[1]) < 0.4 and t - g["t1"] < 20), None)
    if g is None: groups.append({"t0": t, "t1": t, "w": w, "d": [d]})
    else: g["t1"] = t; g["d"].append(d)
ok = sum(1 for g in groups if min(g["d"]) < 0.5)
for g in groups:
    print(f"t={g['t0']:.0f}-{g['t1']:.0f} at {g['w'][0]:.2f},{g['w'][1]:.2f} n {len(g['d'])} mover dist min {min(g['d']):.2f} median {np.median(g['d']):.2f}")
print(f"cue groups {len(groups)}, on the mover (min < 0.5 m) {ok}")
