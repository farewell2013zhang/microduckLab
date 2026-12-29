# t8 copy of vision-sim/debug/design_054/eval_explore.py: also reads LOG_CAMSYNC logs (rows starting with "cs")
"""eval_explore.py RUN.jsonl [OUT.png]: score a step E exploration run (vnav-twin EXPLORE=1, design 054 section 16).

Map frame -> world: least-squares rigid fit of the final node poses to their true poses (as step D's h2w); written
to RUN.h2w ("x,y,deg") for running step D on this map. Node error after that fit, and with the frame tied at
node 0 only (what the robot itself knows).
Coverage: true free floor the robot can stand on (>= 0.155 m from obstacles / drops, connected to the start) that
the map calls floor (5 cm cells). Obstacles: share of map obstacle cells within 5 cm of a true obstacle; share of
true wall-edge cells with a map obstacle within 5 cm (+ a cell); obstacle clusters <= 3 cells and how many are
false. Drops: share of the true stair hole cells the map marks drop or obstacle; map drop cells > 10 cm from a
true drop. Time, path length, how goals ended. Collisions from design_053/score_run.py.
Drawing: truth grey, map floor white, map obstacles green (within 7.5 cm) or red, drops magenta, uncovered
reachable floor yellow, true path black, frontier targets orange (blocked: red cross)."""
import json, sys, subprocess
import numpy as np, cv2
from pathlib import Path

H = Path("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054")  # t8 copy: original location
T = np.load(H.parent / "design_053" / "truth_map.npz")
occ, drop, tr, tx0, ty0 = T["occ"].astype(bool), T["drop"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
run = sys.argv[1]
base = run[:-6] if run.endswith(".jsonl") else run
S = json.load(open(run + ".slam.json"))
N = [n for n in S["nodes"] if n["truth"]]
b = open(run + ".slam.grid", "rb").read()
nl = b.index(b"\n")
h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
R = [json.loads(l) for l in open(run) if '"d_odom"' in l[:20000]]  # t8 copy: LOG_CAMSYNC rows start with "cs" 
E = [json.loads(l) for l in open(base + ".explore.jsonl")]

# map -> world, least squares on node positions
P = np.array([n["pose"][:2] for n in N])
Q = np.array([n["truth"][:2] for n in N])
pc, qc = P.mean(0), Q.mean(0)
U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
Rm = (U @ Vt).T
if np.linalg.det(Rm) < 0:
    Vt[-1] *= -1
    Rm = (U @ Vt).T
th = np.arctan2(Rm[1, 0], Rm[0, 0])
t = qc - Rm @ pc
open(base + ".h2w", "w").write(f"{t[0]:.4f},{t[1]:.4f},{np.degrees(th):.3f}")
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
ef = np.hypot(*((P @ Rm.T + t) - Q).T)
eth = np.degrees(np.abs(wrap(np.array([n["pose"][2] for n in N]) + th - np.array([n["truth"][2] for n in N]))))
# tied at node 0
n0 = N[0]
th0 = n0["truth"][2] - n0["pose"][2]
R0 = np.array([[np.cos(th0), -np.sin(th0)], [np.sin(th0), np.cos(th0)]])
e0 = np.hypot(*(((P - P[0]) @ R0.T + Q[0]) - Q).T)


def w(ii, jj):
    x = h["x0"] + (ii + .5) * h["res"]
    y = h["y0"] + (jj + .5) * h["res"]
    return Rm[0, 0] * x + Rm[0, 1] * y + t[0], Rm[1, 0] * x + Rm[1, 1] * y + t[1]


def tcell(X, Y):
    return np.clip(((Y - ty0) / tr).astype(int), 0, occ.shape[0] - 1), np.clip(((X - tx0) / tr).astype(int), 0, occ.shape[1] - 1)


dto = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * tr
dtd = cv2.distanceTransform((~drop).astype(np.uint8), cv2.DIST_L2, 5) * tr
dfree = cv2.distanceTransform((~(occ | drop)).astype(np.uint8), cv2.DIST_L2, 5) * tr
# reachable true floor from the start
st = R[0]["truth"]
stand = (dfree >= 0.155).astype(np.uint8)
n, lab = cv2.connectedComponents(stand, connectivity=8)
sj, si = tcell(np.array([st[0]]), np.array([st[1]]))
reach = lab == lab[sj[0], si[0]]
# own map looked up for every 1 cm truth cell (world -> map frame -> own cell); 255 = outside the own grid
tj_, ti_ = np.mgrid[0:occ.shape[0], 0:occ.shape[1]]
WX, WY = tx0 + (ti_ + .5) * tr - t[0], ty0 + (tj_ + .5) * tr - t[1]
MX, MY = Rm[0, 0] * WX + Rm[1, 0] * WY, Rm[0, 1] * WX + Rm[1, 1] * WY  # inverse rotation
oi = np.floor((MX - h["x0"]) / h["res"]).astype(int)
oj = np.floor((MY - h["y0"]) / h["res"]).astype(int)
ins = (oi >= 0) & (oj >= 0) & (oi < h["w"]) & (oj < h["h"])
own = np.full(occ.shape, 255, np.uint8)
own[ins] = g[oj[ins], oi[ins]]
cover = ((own == 0) & reach).sum() / reach.sum()
jj, ii = np.where(g == 1)
X, Y = w(ii, jj)
d = dto[tcell(X, Y)]
prec = (d < 0.05).mean()
o = np.zeros_like(occ, np.uint8)
o[tcell(X, Y)] = 1
od = cv2.distanceTransform((1 - o).astype(np.uint8), cv2.DIST_L2, 5) * tr
edge = occ & (cv2.dilate((~occ & ~drop).astype(np.uint8), np.ones((3, 3))) > 0)
ej, ei = np.where(edge)
EX, EY = tx0 + (ei + .5) * tr, ty0 + (ej + .5) * tr
inside = (np.abs(EX) < 3.95) & (np.abs(EY) < 2.95)
rec = (od[ej[inside], ei[inside]] < 0.05 + h["res"]).mean()
nc, lab2, stc, _ = cv2.connectedComponentsWithStats((g == 1).astype(np.uint8), connectivity=8)
small = [k for k in range(1, nc) if stc[k, 4] <= 3]
fs = sum(1 for k in small if dto[tcell(*w(*np.where(lab2 == k)[::-1]))].min() >= 0.05)
# drops
hole = drop & (dfree < 1)
# the stair hole: true drop cells inside the house; marked if the own map has a drop or obstacle within 5 cm
own_dr = cv2.dilate(((own == 2) | (own == 1)).astype(np.uint8), np.ones((11, 11))) > 0
HX, HY = tx0 + (ti_ + .5) * tr, ty0 + (tj_ + .5) * tr
hole = drop & (HX > -0.4) & (HX < 0.0) & (HY > -1.4) & (HY < -0.7)  # the stair hole (apartment.xml)
hole_marked = (own_dr & hole).sum() / max(hole.sum(), 1)
jj, ii = np.where(g == 2)
Xd, Yd = w(ii, jj)
inside_house = (np.abs(Xd) < 3.9) & (np.abs(Yd) < 2.9)
false_drops = int(((dtd[tcell(Xd, Yd)] > 0.10) & inside_house).sum())
# run
tt = R[-1]["sim_t"] - R[0]["sim_t"]
path = sum(np.hypot(R[i + 1]["truth"][0] - R[i]["truth"][0], R[i + 1]["truth"][1] - R[i]["truth"][1]) for i in range(len(R) - 1))
ends = {}
for e in E:
    if "result" in e:
        ends[(e["kind"], e["result"])] = ends.get((e["kind"], e["result"]), 0) + 1
sel = [e for e in E if "target" in e]
sc = subprocess.run([sys.executable, str(H.parent / "design_053" / "score_run.py"), run], capture_output=True, text=True).stdout
print(f"== {Path(run).name}: {tt:.0f} s, walked {path:.1f} m, goals {len(sel)}; ends {ends}")
print(f"  coverage of reachable floor {cover * 100:.1f}%  |  obstacle cells {len(X)}: within 5 cm {prec * 100:.1f}%, true wall edge covered {rec * 100:.1f}%, clusters<=3 {len(small)} ({fs} false)")
last_sel = sel[-1] if sel else {}
print(f"  frontiers left unreachable at the end {last_sel.get('n_unreachable', '-')}, goals on the tight route {sum(1 for e in sel if e.get('tight'))}")
print(f"  stair hole marked {hole_marked * 100:.0f}%, false drop cells {false_drops}  |  nodes {len(N)}, loops {sum(1 for e in S['edges'] if e['loop'])}")
print(f"  node error after fit mean {ef.mean() * 100:.1f} max {ef.max() * 100:.1f} cm, heading mean {eth.mean():.1f} max {eth.max():.1f} deg; tied at node 0 mean {e0.mean() * 100:.1f} max {e0.max() * 100:.1f} cm")
for l in sc.splitlines():
    if "collision" in l or "static:" in l or "event t=" in l or "under overhang" in l:
        print("  " + l.strip()[:200])
if len(sys.argv) > 2:
    S_ = 80
    im = np.full((int(6.2 * S_), int(8.2 * S_), 3), 255, np.uint8)
    X0, Y1 = -4.1, 3.1
    P_ = lambda x, y: (int((x - X0) * S_), int((Y1 - y) * S_))
    py, px = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    tj, ti = tcell(X0 + px / S_, Y1 - py / S_)
    im[occ[tj, ti]] = (190, 190, 190)
    ys, xs = np.where(reach[::3, ::3] & (own[::3, ::3] != 0))
    for y_, x_ in zip(ys * 3, xs * 3):
        cv2.circle(im, P_(tx0 + x_ * tr, ty0 + y_ * tr), 1, (0, 220, 255), -1)
    for k, col in ((1, None), (2, (200, 0, 200))):
        jj, ii = np.where(g == k)
        X, Y = w(ii, jj)
        for x_, y_ in zip(X, Y):
            c_ = col or ((0, 160, 0) if dto[tcell(np.array([x_]), np.array([y_]))][0] < 0.075 else (0, 0, 230))
            cv2.circle(im, P_(x_, y_), 2, c_, -1)
    pts = np.array([P_(r["truth"][0], r["truth"][1]) for r in R[::5]], np.int32)
    cv2.polylines(im, [pts], False, (0, 0, 0), 1)
    blocked = set()
    for e in E:
        for b_ in e.get("blocked", []):
            blocked.add(tuple(b_))
    for e in sel:
        q = np.array(e["target"])
        x_, y_ = Rm @ q + t
        cv2.circle(im, P_(x_, y_), 4, (0, 140, 255), 1)
    for q in blocked:
        x_, y_ = Rm @ np.array(q) + t
        cv2.drawMarker(im, P_(x_, y_), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    cv2.circle(im, P_(st[0], st[1]), 6, (255, 0, 0), 2)
    cv2.putText(im, f"{Path(run).name} {tt:.0f}s cover {cover * 100:.0f}% obst5cm {prec * 100:.0f}% wall {rec * 100:.0f}%", (5, 15), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(sys.argv[2], im)
    print("  " + sys.argv[2])
