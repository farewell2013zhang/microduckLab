"""analyse.py RUN K0 K1 SHAPE MAPGOALS: for frames K0..K1 (all-line index) the true nearest point of SHAPE to the
trunk origin, its distance, the front-corner radius margin; the corner moved into the odometry frame (the robot's
map frame, rigid transform from that frame's truth/odom pair); for each map snapshot in MAPGOALS (end-of-goal maps):
the cell at the true corner, nearest obstacle cell to the true corner (position error), and what plan::nearest()
(cell-edge distance, turn_r 0.13) would return from the odom pose."""
import json, sys, math, pickle, numpy as np
run, k0, k1, shape = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
mg = [int(v) for v in sys.argv[5].split(",")]
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
SH = {n: P for n, P, mv in pickle.load(open("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl", "rb"))}
P = SH[shape]
L = open(G + run + ".jsonl").readlines()
RES, SIDE = 0.05, 200
maps = {}
for g in mg:
    m = np.frombuffer(open(f"{G}{run}.jsonl.map{g}", "rb").read(), np.uint8).reshape(SIDE, SIDE)
    oi, oj = map(int, open(f"{G}{run}.jsonl.map{g}.org").read().split())
    maps[g] = (m, oi, oj)
def cell(g, x, y):
    m, oi, oj = maps[g]; i, j = math.floor((x + 5) / RES) - oi, math.floor((y + 5) / RES) - oj
    return int(m[j, i]) if 0 <= i < SIDE and 0 <= j < SIDE else -1
def obst_cells(g, x, y, r):
    m, oi, oj = maps[g]; out = []
    ci, cj = math.floor((x + 5) / RES), math.floor((y + 5) / RES); k = int(r / RES) + 2
    for dj in range(-k, k + 1):
        for di in range(-k, k + 1):
            i, j = ci + di - oi, cj + dj - oj
            if 0 <= i < SIDE and 0 <= j < SIDE and m[j, i] in (2, 3):
                cx, cy = (ci + di + .5) * RES - 5, (cj + dj + .5) * RES - 5
                ex, ey = max(abs(cx - x) - RES / 2, 0), max(abs(cy - y) - RES / 2, 0)
                out.append((math.hypot(ex, ey), math.hypot(cx - x, cy - y), cx, cy, int(m[j, i])))
    return sorted(out)
def nearest_pt(x, y):
    best = (9, None)
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]; d = b - a; t = np.clip(((np.array([x, y]) - a) @ d) / (d @ d), 0, 1); q = a + t * d
        best = min(best, (math.hypot(x - q[0], y - q[1]), tuple(q)), key=lambda v: v[0])
    return best
names = {0: "unk", 1: "free", 2: "OBST", 3: "drop", 4: "clear", -1: "out"}
for k in range(k0, k1 + 1):
    d = json.loads(L[k]); tx, ty, tth = d["truth"]; ox, oy, oth = d["odom"]
    D, q = nearest_pt(tx, ty)
    rel = math.degrees((math.atan2(q[1] - ty, q[0] - tx) - tth + math.pi) % (2 * math.pi) - math.pi)
    a = oth - tth; c, s = math.cos(a), math.sin(a)
    qo = (ox + c * (q[0] - tx) - s * (q[1] - ty), oy + s * (q[0] - tx) + c * (q[1] - ty))
    line = f"{k} t {d['t']:.2f} {d['mode'][:22]:22s} vx {d['vx']} vyaw {d['vyaw']:+.2f} | true nearest pt of {shape} {np.round(q,3).tolist()} dist from trunk origin {100*D:.1f} cm (bearing {rel:+.0f} deg) -> odom {np.round(qo,3).tolist()}"
    for g in mg:
        oc = obst_cells(g, qo[0], qo[1], 0.3)
        nr = obst_cells(g, ox, oy, 0.16)
        line += f"\n    map{g}: cell at true pt {names[cell(g, *qo)]}; nearest obst cell to true pt: " + (f"centre {100*oc[0][1]:.1f} cm (edge {100*oc[0][0]:.1f})" if oc else "none <30cm")
        line += "; plan::nearest from odom pose: " + (f"{100*nr[0][0]:.1f} cm (cell {nr[0][2]:.3f},{nr[0][3]:.3f}) -> {'NO in-place turn' if nr[0][0] < 0.13 else 'turn ok'}" if nr else "none -> turn ok")
    print(line)
