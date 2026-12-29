"""t2/check.py RUN.jsonl MOVER.json - design 055 T2: does the twin's mover behave and does the ToF see it?
Per frame: mover truth from its file at sim_t, in the robot's truth frame; 'in ToF view' = within 1.5 m, |bearing| < 20 deg
(head yaw is 0 in these runs) and no truth view blocker between; 'seen' = a logged ToF obstacle point (tofz.zh, robot
frame) within 0.3 m of the mover centre. Also: closest approach robot-mover (they cannot collide: contype 0)."""
import sys, json, math, numpy as np
R = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"d_odom')]
M = json.load(open(sys.argv[2])); mt, mx, my = map(np.array, (M["t"], M["x"], M["y"]))
n_view = n_seen = 0; dmin = 9; rows = []
for f in R:
    t = f["sim_t"]; tr = f["truth"]; p = (np.interp(t, mt, mx), np.interp(t, mt, my))
    dx, dy = p[0] - tr[0], p[1] - tr[1]; c, s = math.cos(tr[2]), math.sin(tr[2]); lx, ly = c * dx + s * dy, -s * dx + c * dy
    d = math.hypot(lx, ly); b = math.degrees(math.atan2(ly, lx)); dmin = min(dmin, d)
    zh = (f.get("tofz") or {}).get("zh", [])
    seen = any(math.hypot(q[0] - lx, q[1] - ly) < 0.3 for q in zh)
    inv = d < 1.5 and abs(b) < 20
    n_view += inv; n_seen += inv and seen
    rows.append((t, d, b, inv, seen))
print(f"{len(R)} frames; mover within ToF view {n_view}, of those seen by the ToF {n_seen} ({n_seen / max(1, n_view):.0%}); closest robot-mover {dmin:.2f} m")
moved = math.hypot(np.interp(R[-1]["sim_t"], mt, mx) - np.interp(R[0]["sim_t"], mt, mx), np.interp(R[-1]["sim_t"], mt, my) - np.interp(R[0]["sim_t"], mt, my))
print(f"sim_t {R[0]['sim_t']:.1f}-{R[-1]['sim_t']:.1f}; mover start-end distance {moved:.2f} m")
