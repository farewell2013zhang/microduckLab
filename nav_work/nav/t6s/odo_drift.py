"""t6s/odo_drift.py RUN.jsonl T_ON: how far a point near the robot at T_ON moves when mapped with the odometry->truth
transform of earlier frames (local-map misalignment from odometry drift), for 5/10/20/40 s before."""
import sys, json, math
R = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
R = [q for q in R if q.get("truth") and q.get("odom")]
t_on = float(sys.argv[2]); k = min(range(len(R)), key=lambda i: abs(R[i]["sim_t"] - t_on))
def tf(q):
    o, t = q["odom"], q["truth"]; a = t[2] - o[2]
    return a, o, t
def apply(q, px, py):
    a, o, t = tf(q); c, s = math.cos(a), math.sin(a); dx, dy = px - o[0], py - o[1]
    return t[0] + c * dx - s * dy, t[1] + s * dx + c * dy
P = R[k]["odom"][:2]; ref = apply(R[k], *P)
out = []
for back in (2, 5, 10, 20, 40):
    j = min(range(len(R)), key=lambda i: abs(R[i]["sim_t"] - (R[k]["sim_t"] - back)))
    p = apply(R[j], *P); out.append(f"{back}s {math.hypot(p[0]-ref[0], p[1]-ref[1])*100:.1f}cm")
print(sys.argv[1].split('/')[-1], "misalignment of the robot's spot vs earlier frames:", ", ".join(out))
