"""score_run.py RUN.jsonl [OUT.png]: score one vnav-twin run against the truth map and draw it.

Collision frame: the duck's collision box (trunk frame x -0.048..0.075, y -0.071..0.071, from truth_map.py) at its
TRUE pose overlaps a static obstacle's exact footprint (truth_shapes.pkl; signed distance, negative = depth).
Overhangs: a static shape whose lowest point (truth_heights.json, from the MuJoCo model) is at or above DUCK_TOP
(default 0.32 m: duck top ~0.28 m in the home pose + margin) is not a collision; frames whose footprint overlaps one
are counted apart ("under overhang"), the robot stood under it (design 054 16.24: the s8 desk top, bottom 0.34 m).
Movable objects (free cubes/balls) are scored apart: their position after the start is not known (the body
server reports only the duck), so a contact with their START footprint is only "maybe". Fall: true trunk height < 0.08 m or over a drop cell.
Drawing (top-down, world frame): truth obstacles black, drops red; the robot's own map at the end of each goal
(odometry frame -> world with the start transform): free green, clear light green, obstacle blue, drop magenta;
true path cyan (red where colliding), goals yellow (numbered)."""
import json, sys
import numpy as np, cv2
from pathlib import Path

H = Path(__file__).parent
T = np.load(H / "truth_map.npz")
occ, drop, res, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
R = [json.loads(l) for l in open(sys.argv[1])]
BX = np.array([[-0.048, -0.071], [0.075, -0.071], [0.075, 0.071], [-0.048, 0.071]])


def cells(x, y):
    return int((y - y0) / res), int((x - x0) / res)


def overlap(tr, grid):
    c, s = np.cos(tr[2]), np.sin(tr[2])
    xs, ys = np.meshgrid(np.arange(-0.048, 0.0751, 0.01), np.arange(-0.071, 0.0711, 0.01))
    wx, wy = tr[0] + c * xs - s * ys, tr[1] + s * xs + c * ys
    j, i = ((wy - y0) / res).astype(int), ((wx - x0) / res).astype(int)
    ok = (j >= 0) & (j < grid.shape[0]) & (i >= 0) & (i < grid.shape[1])
    return bool(grid[j[ok], i[ok]].any())


import pickle
SH = pickle.load(open(H / "truth_shapes.pkl", "rb"))
import os
TOP = float(os.environ.get("DUCK_TOP", "0.32"))
HZ = json.load(open(H / "truth_heights.json"))
OVER = {n for n, (lo, hi) in HZ.items() if lo >= TOP}
SH_OVER = [(n, P, mv) for n, P, mv in SH if n in OVER]
SH = [(n, P, mv) for n, P, mv in SH if n not in OVER]


from geom2d import sd


def body(tr):
    c, s_ = np.cos(tr[2]), np.sin(tr[2])
    return np.array([[tr[0] + c * x - s_ * y, tr[1] + s_ * x + c * y] for x, y in BX])


def clearance(tr, movable):
    A = body(tr); ctr = np.array(tr[:2])
    ds = [sd(A, P) for _, P, mv in SH if mv == movable and np.hypot(*(P - ctr).T).min() < 1.0 or mv == movable and np.abs(P - ctr).max() < 5 and _near(P, ctr)]
    return min(ds) if ds else np.inf


def _near(P, ctr):  # long walls: the centre may be far from every corner; test the bounding box
    lo, hi = P.min(0) - 0.3, P.max(0) + 0.3
    return bool(np.all(ctr >= lo) and np.all(ctr <= hi))


clr = [clearance(r["truth"], False) for r in R]
under = [any(sd(body(r["truth"]), P) < 0 for _, P, _ in SH_OVER if _near(P, np.array(r["truth"][:2]))) for r in R]
clr_mv = [clearance(r["truth"], True) for r in R]
coll = [c < 0 for c in clr]
over_drop = [overlap(r["truth"], drop) and False for r in R]  # the trunk may hang over an edge: count by height instead
goals = sorted({r["goal"] for r in R})
reached = {}
for g in goals:
    rs = [r for r in R if r["goal"] == g]
    reached[g] = rs[-1]["mode"] == "Reached" or np.hypot(rs[-1]["truth"][0] - rs[-1]["goal_w"][0], rs[-1]["truth"][1] - rs[-1]["goal_w"][1]) < 0.2
# collision events: runs of colliding frames
ev, prev = [], False
for k, c in enumerate(coll):
    if c and not prev:
        ev.append(k)
    prev = c
dt = np.median(np.diff([r["t"] for r in R])) if len(R) > 1 else 0
walked = sum(np.hypot(R[k]["truth"][0] - R[k - 1]["truth"][0], R[k]["truth"][1] - R[k - 1]["truth"][1]) for k in range(1, len(R)))
us = np.array([r["us"] for r in R])
print(f"{Path(sys.argv[1]).name}: frames {len(R)} ({len(R) * dt:.0f} s), walked {walked:.1f} m, goals reached {sum(reached.values())}/{len(goals)}, "
      f"collision events {len(ev)} ({sum(coll)} frames) at t={[round(R[k]['t'], 1) for k in ev]}, "
      f"vnav time per frame median {np.median(us):.0f} us max {us.max():.0f} us")
print(f"  static: min clearance {100 * min(clr):.1f} cm, deepest {100 * max(0, -min(clr)):.1f} cm, frames closer than 1 cm {sum(c < 0.01 for c in clr)}; "
      f"movable (start footprint, maybe): contact events {sum(1 for k, c in enumerate(clr_mv) if c < 0 and (k == 0 or clr_mv[k - 1] >= 0))}")
print(f"  under overhang (bottom >= {TOP} m: {sorted(OVER)}): events {sum(1 for k, u in enumerate(under) if u and (k == 0 or not under[k - 1]))} ({sum(under)} frames)")
# narrow-passage rule (user 2026-11-27, design 054 17.15): a contact is NOT penalised when the true passage at the
# contact is narrow (width <= NARROW_W, default 0.41 m = 0.31 m the robot needs + 0.10) and it is light (depth <=
# NARROW_D, default 2 cm). Passage width at a pose = min over directions of the two opposite ray lengths from the body
# centre to a static ground-level obstacle (overhangs excluded) or a drop, on a 1 cm raster. Everything else = penalised.
NW, ND = float(os.environ.get("NARROW_W", "0.41")), float(os.environ.get("NARROW_D", "0.02"))
_blk = drop.astype(np.uint8).copy()
for _, P_, mv_ in SH:
    if not mv_:
        cv2.fillPoly(_blk, [np.round(np.column_stack(((P_[:, 0] - x0) / res, (P_[:, 1] - y0) / res))).astype(np.int32)], 1)


def width(tr, rmax=1.0):
    best = np.inf
    rs = np.arange(0, rmax, res / 2)
    for a in np.radians(np.arange(0, 180, 5)):
        tot = 0.0
        for sg in (1, -1):
            xs, ys = tr[0] + sg * rs * np.cos(a), tr[1] + sg * rs * np.sin(a)
            j, i = ((ys - y0) / res).astype(int), ((xs - x0) / res).astype(int)
            ok = (j >= 0) & (j < _blk.shape[0]) & (i >= 0) & (i < _blk.shape[1])
            hit = np.where(~ok | (_blk[np.clip(j, 0, _blk.shape[0] - 1), np.clip(i, 0, _blk.shape[1] - 1)] > 0))[0]
            tot += rs[hit[0]] if len(hit) else rmax
        best = min(best, tot)
    return best


npen = nnar = 0
for k in ev:
    j = k
    while j + 1 < len(R) and coll[j + 1]:
        j += 1
    nm = min(((sd(body(R[i]["truth"]), P), n_) for i in range(k, j + 1) for n_, P, mv in SH if not mv and _near(P, np.array(R[i]["truth"][:2]))))
    wd = min(width(R[i]["truth"]) for i in range(k, j + 1))
    nar = wd <= NW and -nm[0] <= ND
    npen += not nar; nnar += nar
    print(f"  event t={R[k]['t']:.1f}-{R[j]['t']:.1f} {R[k]['mode'].split()[0]:5s} depth {100 * -nm[0]:.1f} cm on {nm[1]}, "
          f"passage {100 * wd:.0f} cm -> {'narrow, light: not penalised' if nar else 'PENALISED'}")
print(f"  penalised collision events {npen} (open space or deep), narrow-passage light contacts {nnar} (not penalised; <= {100 * NW:.0f} cm, <= {100 * ND:.0f} cm deep)")

if len(sys.argv) > 2:
    S = 2  # px per truth cell (1 cm)
    img = np.full(occ.shape + (3,), 255, np.uint8)
    img[occ] = (0, 0, 0)
    img[drop] = (0, 0, 220)
    # the robot's map at the end of the last goal, odometry -> world
    r0 = R[0]
    gw, go = np.array(r0["goal_w"]), np.array(r0["goal_o"])
    # world->odom was: o = so + Rot(dth) (w - tw); recover from the first goal and the first frame's poses
    tw, so = np.array(r0["truth"]), np.array(r0["odom"])
    dth = so[2] - tw[2]
    mp = Path(sys.argv[1] + f".map{goals[-1]}")
    if mp.exists():
        m = np.frombuffer(mp.read_bytes(), np.uint8).reshape(200, 200)
        col = {1: (120, 220, 120), 2: (220, 120, 40), 3: (220, 0, 220), 4: (200, 245, 200)}
        jj, ii = np.nonzero(m)
        og = Path(str(mp) + ".org")  # window offset in cells (design 054 17.38: the local map follows the robot)
        oi, oj = map(int, og.read_text().split()) if og.exists() else (0, 0)
        ox, oy = (ii + oi) * 0.05 - 5 + 0.025, (jj + oj) * 0.05 - 5 + 0.025
        c, s = np.cos(-dth), np.sin(-dth)
        wx, wy = tw[0] + c * (ox - so[0]) - s * (oy - so[1]), tw[1] + s * (ox - so[0]) + c * (oy - so[1])
        for v, x, y in zip(m[jj, ii], wx, wy):
            a, b = cells(x, y)
            if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and not occ[a, b]:
                cv2.rectangle(img, (b - 2, a - 2), (b + 2, a + 2), col[int(v)], -1)
    img = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    for k in range(1, len(R)):
        a, b = cells(*R[k - 1]["truth"][:2]), cells(*R[k]["truth"][:2])
        cv2.line(img, (a[1] * S, a[0] * S), (b[1] * S, b[0] * S), (0, 0, 255) if coll[k] else (200, 160, 0), 2)
    for g in goals:
        gw = [r for r in R if r["goal"] == g][0]["goal_w"]
        a = cells(*gw)
        cv2.circle(img, (a[1] * S, a[0] * S), 8, (0, 200, 255), -1)
    img = img[::-1].copy()  # +y up; write the numbers after the flip so they read upright
    for g in goals:
        a = cells(*[r for r in R if r["goal"] == g][0]["goal_w"])
        cv2.putText(img, str(g), (a[1] * S + 10, img.shape[0] - a[0] * S), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 200), 2)
    cv2.imwrite(sys.argv[2], img)
    print(sys.argv[2])
