"""t1/gen.py RUN.jsonl SEED OUT.jsonl - design 055 T1: a scripted moving target + a fake tracker on a recorded twin run.

Truth only builds the scenario; the output holds what the robot would have (odometry pose d_odom, SLAM pose pose_h,
the fake tracker's output) plus the target's truth in the d_odom frame for scoring.

Target: walks routes between random reachable points of the true apartment (clearance >= 0.15 m), speed 0.3-1.2 m/s
per leg (waypoints within 5 m of the robot at that time: a pet nearby), stops 2-15 s at half the waypoints. Starts 1.5-4 m from the robot in clear view.
Head (open loop for T1): while locked it points at the TRUE target (ideal controller), yaw limited to +-1.40 rad; else
it holds. Camera horizontal half view 13.1 deg (twin camera 360x640 upright, fovy 45).
View blockers: truth geoms with top >= 0.25 m (camera ~0.2 m high, target ~0.3 m).
Fake tracker (the real one's habits, design 055 section 6):
- acquires a target that is visible and moving (> 0.1 m/s) for 0.3 s;
- loses it after 0.8 s not visible -> drop "lost"; drops a target still (< 0.05 m/s) for 3 s -> drop "still";
- bearing noise 2 deg (5 % of frames 6 deg); wrong lock 1-3 s at a random bearing in view, ~1 per 60 s locked;
- distance hints: ToF when < 2.0 m (sd 0.03 m; the ToF sits on the head, which points at a locked target); foot point when < 4 m in 70 % of frames (sd 0.1 x distance).
"""
import sys, json, math, heapq, pickle
import numpy as np, cv2

run, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed)
import os
LEASH = float(os.environ.get('LEASH', '5'))
# T1b: HEADREAL=1 -> head turns <= 3 rad/s toward the 0.1 s old bearing, and the tracker's bearing is made with a 50 ms
# stale head yaw (camera vs encoder time); FRAME=odom -> the robot's own odometry (field odom) instead of d_odom
HEADREAL = os.environ.get('HEADREAL') == '1'; FRAME = os.environ.get('FRAME', 'd_odom')  # waypoints within LEASH m of the robot; 0 = anywhere
D53 = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/"
T = np.load(D53 + "truth_map.npz")
occ, drop, r, x0, y0 = T["occ"].astype(bool), T["drop"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
heights = json.load(open(D53 + "truth_heights.json"))
shapes = pickle.load(open(D53 + "truth_shapes.pkl", "rb"))

# view blockers on a 2 cm grid
VR = 0.02
vw, vh = int(9.0 / VR), int(7.0 / VR)
view = np.zeros((vh, vw), np.uint8)
for name, poly, movable in shapes:
    hb = heights.get(name)
    if hb is None or hb[1] < 0.25 or hb[0] > 0.2:
        continue
    pts = np.round((poly - [x0, y0]) / VR).astype(np.int32)
    cv2.fillPoly(view, [pts], 1)
view = view.astype(bool)

def blocked(a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / (VR * 0.5)) + 1
    for k in range(1, n):
        f = k / n
        i = int((a[0] + f * (b[0] - a[0]) - x0) / VR); j = int((a[1] + f * (b[1] - a[1]) - y0) / VR)
        if 0 <= i < vw and 0 <= j < vh and view[j, i]:
            return True
    return False

# walkable grid for the target, 5 cm
GR = 0.05
free = (~(occ | drop)).astype(np.uint8)
dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * r
walk = cv2.resize((dist >= 0.15).astype(np.uint8), (int(9.0 / GR), int(7.0 / GR)), interpolation=cv2.INTER_NEAREST).astype(bool)
gh, gw = walk.shape
def cell(p): return int((p[1] - y0) / GR), int((p[0] - x0) / GR)
def ctr(c): return [x0 + (c[1] + .5) * GR, y0 + (c[0] + .5) * GR]

def route(a, b):
    sa, sb = cell(a), cell(b)
    if not walk[sa] or not walk[sb]:
        return None
    g = {sa: 0.0}; prev = {}; q = [(0.0, sa)]
    while q:
        d, c = heapq.heappop(q)
        if c == sb:
            break
        if d > g.get(c, 1e9):
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0: continue
                n = (c[0] + di, c[1] + dj)
                if 0 <= n[0] < gh and 0 <= n[1] < gw and walk[n]:
                    nd = d + math.hypot(di, dj)
                    if nd < g.get(n, 1e9):
                        g[n] = nd; prev[n] = c; heapq.heappush(q, (nd, n))
    if sb not in g:
        return None
    p = [sb]
    while p[-1] != sa:
        p.append(prev[p[-1]])
    return [ctr(c) for c in p[::-1]]

R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
R = [f for f in R if f.get("truth") and f.get("nav") and f["nav"].get("pose_h")]
ts = np.array([f["sim_t"] for f in R])
t0, t1 = ts[0], ts[-1]

# target start: 1.5-4 m from the robot's start, in view
rs = R[0]["truth"]
wi = np.argwhere(walk)
for _ in range(5000):
    c = wi[rng.integers(len(wi))]; p = ctr(c)
    d = math.hypot(p[0] - rs[0], p[1] - rs[1])
    if 1.5 < d < 4.0 and not blocked(rs, p):
        start = p; break

# target timeline: list of (t, x, y)
traj = [(t0, start[0], start[1])]
t, pos = t0, start
while t < t1:
    for _ in range(200):
        c = wi[rng.integers(len(wi))]; goal = ctr(c)
        rk = min(int(np.searchsorted(ts, t)), len(R) - 1); rp = R[rk]["truth"]  # stay around the robot (a pet nearby)
        if 1.0 < math.hypot(goal[0] - pos[0], goal[1] - pos[1]) < 6.0 and (LEASH <= 0 or math.hypot(goal[0] - rp[0], goal[1] - rp[1]) < LEASH):
            pa = route(pos, goal)
            if pa: break
    v = rng.uniform(0.3, 1.2)
    for a, b in zip(pa[:-1], pa[1:]):
        t += math.hypot(b[0] - a[0], b[1] - a[1]) / v
        traj.append((t, b[0], b[1]))
    pos = pa[-1]
    if rng.random() < 0.5:
        t += rng.uniform(2, 15); traj.append((t, pos[0], pos[1]))
TT = np.array(traj)
def tgt(t):
    return np.array([np.interp(t, TT[:, 0], TT[:, 1]), np.interp(t, TT[:, 0], TT[:, 2])])

def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def rel(p, q):  # q in p's frame
    dx, dy = q[0] - p[0], q[1] - p[1]; c, s = math.cos(p[2]), math.sin(p[2])
    return [c * dx + s * dy, -s * dx + c * dy, wrap(q[2] - p[2])]
def comp(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return [p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap(p[2] + d[2])]

HALF = math.radians(13.1); YAWLIM = 1.40
SCAN = [0.0, 0.45, 0.9, 0.45, 0.0, -0.45, -0.9, -0.45]
head = 0.0
locked = False; vis_t = 0.0; miss_t = 0.0; still_t = 0.0; wrong_until = -1; wrong_b = 0.0
fo = open(out, "w")
prev_t = None
brg_hist, head_hist = [], []
n_vis = n_lock = 0
for f in R:
    t = f["sim_t"]; dt = 0.0 if prev_t is None else t - prev_t; prev_t = t
    tr = f["truth"]; p = tgt(t); pv = tgt(t - 0.2)
    spd = math.hypot(*(p - pv)) / 0.2
    rl = rel(tr, [p[0], p[1], 0.0]); dist_t = math.hypot(rl[0], rl[1]); brg = math.atan2(rl[1], rl[0])
    brg_hist.append((t, brg)); head_hist.append((t, head))
    brg_hist = [x for x in brg_hist if x[0] > t - 0.5]; head_hist = [x for x in head_hist if x[0] > t - 0.5]
    if locked and HEADREAL:
        tb = [b for (tt, b) in brg_hist if tt <= t - 0.1]
        want = max(-YAWLIM, min(YAWLIM, tb[-1] if tb else brg))
        head += max(-3.0 * dt, min(3.0 * dt, want - head))
    elif locked:
        head = max(-YAWLIM, min(YAWLIM, brg))
    else:  # search in fixations (gaze.py yaw points), 1 s each
        head = SCAN[int(t) % len(SCAN)]
    in_view = abs(wrap(brg - head)) <= HALF and dist_t <= 20.0 and not blocked(tr, p)
    n_vis += in_view
    drop_r = None
    if not locked:
        vis_t = vis_t + dt if (in_view and spd > 0.1) else 0.0
        if vis_t >= 0.3:
            locked = True; miss_t = 0.0; still_t = 0.0
    else:
        miss_t = miss_t + dt if not in_view else 0.0
        still_t = still_t + dt if spd < 0.05 else 0.0
        if miss_t >= 0.8:
            locked = False; drop_r = "lost"; vis_t = 0.0
        elif still_t >= 3.0:
            locked = False; drop_r = "still"; vis_t = 0.0
    obs = None
    if locked and in_view:
        n_lock += 1
        if wrong_until < t and rng.random() < dt / 60.0:
            wrong_until = t + rng.uniform(1, 3); wrong_b = head + rng.uniform(-HALF, HALF)
        if t < wrong_until:
            obs = {"b": wrap(wrong_b), "wrong": True}
        else:
            sd = math.radians(6.0 if rng.random() < 0.05 else 2.0)  # design 055 section 6: 2 deg
            stale = head
            if HEADREAL:
                old = [h for (tt, h) in head_hist if tt <= t - 0.05]
                stale = old[-1] if old else head
            obs = {"b": wrap(brg - head + stale + rng.normal(0, sd))}
            if dist_t < 2.0:
                obs["tof"] = [dist_t + rng.normal(0, 0.03), 0.03]
            elif dist_t < 4.0 and rng.random() < 0.7:
                obs["foot"] = [dist_t * (1 + rng.normal(0, 0.1)), 0.1 * dist_t]
    # truth target in the d_odom frame (what the estimator should output)
    od = f[FRAME]
    tg_od = comp(od, rel(tr, [p[0], p[1], 0.0]))
    rec = {"t": t, "odom": od, "pose_h": f["nav"]["pose_h"], "head": head, "half": HALF, "locked": locked,
           "obs": obs, "drop": drop_r, "truth_tgt": tg_od[:2], "tgt_w": p.tolist(), "rob_w": tr, "in_view": in_view,
           "tgt_speed": spd, "goal": f.get("goal")}
    fo.write(json.dumps(rec) + "\n")
print(f"{out}: {len(R)} frames, {t1 - t0:.0f} s, target legs {len(traj)}, in view {n_vis / len(R):.1%}, locked+seen {n_lock / len(R):.1%}")
