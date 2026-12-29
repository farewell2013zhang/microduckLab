"""replay_map.py RUN T0 T1 OUT.npz: offline approximation of the twin's local map (vnav map.rs) with and without
MAP_HIT_KEEP. The ToF frames are NOT the logged ones (those are the noise-injected SLAM copy without heights):
each frame's 64 beams are ray-cast against the truth shapes (truth_shapes.pkl polygons + truth_heights.json, walls
0-2.5 m) and the floor plane, from the logged head pose (tof_pos, tof_quat, gravity, trunk_h) at the TRUTH pose,
then projected with a port of tof.rs::project and added with a port of map.rs::add_tof at the logged ODOMETRY pose
(as the twin does). Validation columns: synthetic vs logged n_hit / n_floor / obst."""
import json, sys, math, pickle, numpy as np
class MPath:
    def __init__(s, poly): s.p = np.asarray(poly, float)
    def contains_points(s, pts):
        x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool); P = s.p; n = len(P)
        for k in range(n):
            (x1, y1), (x2, y2) = P[k], P[(k + 1) % n]
            cond = (y1 > y) != (y2 > y)
            with np.errstate(divide='ignore', invalid='ignore'):
                xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            ins ^= cond & (x < xi)
        return ins
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g")
D = Path("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053")
run, T0, T1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
R = [json.loads(l) for l in open(G / f"{run}.jsonl")]
W = [r for r in R if T0 <= r["t"] <= T1]
cx = np.mean([r["truth"][0] for r in W]); cy = np.mean([r["truth"][1] for r in W])
S = pickle.load(open(D / "truth_shapes.pkl", "rb"))
H = json.load(open(D / "truth_heights.json"))
shapes = []
for name, poly, mov in S:
    if mov: continue
    poly = np.asarray(poly)
    if np.min(np.hypot(poly[:, 0] - cx, poly[:, 1] - cy)) > 4.0 and not (poly[:, 0].min() - 4 < cx < poly[:, 0].max() + 4 and poly[:, 1].min() - 4 < cy < poly[:, 1].max() + 4):
        continue
    lo, hi = H.get(name, [0.0, 2.5])
    shapes.append((name, MPath(poly), lo, hi))
print("shapes", [s[0] for s in shapes])

def qmul(a, b):
    return np.array([a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3], a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
                     a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1], a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]])
def qrot(q, v):
    p = qmul(qmul(q, [0, *v]), [q[0], -q[1], -q[2], -q[3]]); return p[1:]
def level(g):
    g = np.asarray(g, float); n = np.linalg.norm(g)
    if n < .5: return np.array([1., 0, 0, 0])
    g = g / n; ax = np.array([-g[1], g[0], 0.]); s = np.linalg.norm(ax); c = -g[2]
    if s < 1e-9: return np.array([1., 0, 0, 0])
    ax /= s; a = math.atan2(s, c)
    return np.array([math.cos(a/2), *(ax * math.sin(a/2))])
FOV = 45.0
half = math.radians(FOV/2 - FOV/8/2); stp = 2*half/7
BEAMS = [np.array([math.cos(half - (i//8)*stp)*math.cos(half - (i%8)*stp), math.cos(half - (i//8)*stp)*math.sin(half - (i%8)*stp), math.sin(half - (i//8)*stp)]) for i in range(64)]
RS = np.arange(0.005, 4.0, 0.004)

def frame(r):
    """zones (kind, x, y, h) in the levelled trunk frame, from ray casting at the truth pose."""
    hd = r["head"]; L = level(hd["gravity"]); s = qrot(L, hd["tof_pos"]); above = s[2] + hd["trunk_h"]
    tx, ty, th = r["truth"]; c, sn = math.cos(th), math.sin(th)
    zs = []
    for b in BEAMS:
        d = qrot(L, qrot(np.array(hd["tof_quat"]), b)); down = -d[2]
        to_floor = above / down if (above > 0 and down > 1e-3) else None
        # world ray
        px = s[0] + RS * d[0]; py = s[1] + RS * d[1]; pz = above + RS * d[2]
        wx = tx + c * px - sn * py; wy = ty + sn * px + c * py
        rr = None
        fl = np.nonzero(pz <= 0)[0]
        lim = fl[0] if len(fl) else len(RS)
        if lim:
            pts = np.c_[wx[:lim], wy[:lim]]
            hitk = lim
            for name, mp, lo, hi in shapes:
                inside = mp.contains_points(pts[:hitk]) & (pz[:hitk] >= lo) & (pz[:hitk] <= hi)
                k = np.nonzero(inside)[0]
                if len(k): hitk = min(hitk, k[0])
            if hitk < lim: rr = RS[hitk]
        if rr is None and len(fl): rr = above / down  # the floor
        if rr is None:  # no return
            if to_floor is not None and to_floor <= 1.0:
                zs.append(("nofloor", s[0] + to_floor*d[0], s[1] + to_floor*d[1], 0.0))
            continue
        x, y, z = s[0] + rr*d[0], s[1] + rr*d[1], above + rr*d[2]
        if down > 0 and rr * down >= above * 0.85:
            rf = to_floor if to_floor is not None else math.inf
            if rf <= 1.0 and rr > rf * 1.3 + 0.05: zs.append(("nofloor", s[0] + rf*d[0], s[1] + rf*d[1], 0.0))
            else: zs.append(("floor", x, y, 0.0))
            continue
        if math.hypot(x, y) < 0.10: zs.append(("close", x, y, 0.0)); continue
        zs.append(("hit", x, y, max(z, 0.0)))
    return zs, (s[0], s[1]), s[2] + hd["trunk_h"]

RES, SIDE, NEVER = 0.05, 200, -np.inf
class Map:
    def __init__(s, keep):
        n = SIDE*SIDE
        s.floor, s.hit, s.drop, s.walked, s.clear, s.seen = [np.full(n, NEVER) for _ in range(6)]
        s.hit_h = np.zeros(n); s.keep = keep; s.keep_t = 20.0; s.sensor_h = 0.0; s.forget = 3.0; s.keep_r = 0.5
        s.travel = 0.0; s.pos = None; s.org = (0, 0)
    def idx(s, x, y):
        h = SIDE*RES/2; i, j = math.floor((x+h)/RES) - s.org[0], math.floor((y+h)/RES) - s.org[1]
        return None if (i < 0 or j < 0 or i >= SIDE or j >= SIDE) else j*SIDE + i
    def recentre(s, x, y):
        c = (s.org[0]*RES, s.org[1]*RES)
        if abs(x-c[0]) <= 2.5 and abs(y-c[1]) <= 2.5: return
        no = (round(x/RES), round(y/RES)); di, dj = no[0]-s.org[0], no[1]-s.org[1]
        for nm in ("floor", "hit", "drop", "walked", "clear", "seen", "hit_h"):
            old = getattr(s, nm).reshape(SIDE, SIDE); new = np.full((SIDE, SIDE), NEVER)
            for j in range(SIDE):
                oj = j + dj
                if 0 <= oj < SIDE:
                    for i in range(SIDE):
                        oi = i + di
                        if 0 <= oi < SIDE: new[j, i] = old[oj, oi]
            setattr(s, nm, new.ravel())
        s.org = no
    def disk(s, v, x, y, r, t):
        k = math.ceil(r/RES)
        for dj in range(-k, k+1):
            for di in range(-k, k+1):
                if (di*di+dj*dj)*RES*RES <= r*r + 1e-9:
                    i = s.idx(x + di*RES, y + dj*RES)
                    if i is not None: v[i] = t
    def is_hit(s, i):
        h = s.hit[i]; return h != NEVER and h >= max(s.floor[i], s.walked[i], s.clear[i]) and h > s.drop[i]
    def kept(s, i, t):
        return s.is_hit(i) and s.hit_h[i] >= 0.03 and t - s.hit[i] <= s.keep_t
    def footprint(s, pose, r, t):
        if s.pos is not None: s.travel += math.hypot(pose[0]-s.pos[0], pose[1]-s.pos[1])
        s.pos = pose[:2]; s.recentre(pose[0], pose[1])
        s.disk(s.walked, pose[0], pose[1], r, t); s.disk(s.seen, pose[0], pose[1], r, s.travel)
    def add_tof(s, zones, sensor, pose, t):
        c, sn = math.cos(pose[2]), math.sin(pose[2]); w = lambda x, y: (pose[0] + c*x - sn*y, pose[1] + sn*x + c*y)
        step = math.radians(FOV/8); tr = s.travel; ev = []
        for kind, x, y, h in zones:
            if kind == "floor":
                wx, wy = w(x, y); sx, sy = w(*sensor)
                n = math.ceil(math.hypot(wx-sx, wy-sy)/(RES/2)); land = s.idx(wx, wy)
                for k in range(n):
                    f = k/n; i = s.idx(sx + f*(wx-sx), sy + f*(wy-sy))
                    if i is None: continue
                    if s.keep and i != land and s.kept(i, t) and s.sensor_h*(1-f) >= s.hit_h[i]: continue
                    if s.is_hit(i): ev.append(("clear", i))
                    s.clear[i] = t; s.seen[i] = tr
                r = min(max(0.5*step*math.hypot(x, y), RES*0.5), 0.08)
                kk = math.ceil(r/RES)
                for dj in range(-kk, kk+1):
                    for di in range(-kk, kk+1):
                        if (di*di+dj*dj)*RES*RES > r*r + 1e-9: continue
                        i = s.idx(wx + di*RES, wy + dj*RES)
                        if i is None: continue
                        if s.keep and i != land and s.kept(i, t): continue
                        if s.is_hit(i) and i != land: ev.append(("smear", i))
                        s.floor[i] = t; s.seen[i] = tr
            elif kind == "nofloor":
                wx, wy = w(x, y); r = min(max(0.5*step*math.hypot(x, y), RES*0.5), 0.08)
                s.disk(s.drop, wx, wy, r, t); s.disk(s.seen, wx, wy, r, tr)
            elif kind == "hit" and h > 0.02:
                wx, wy = w(x, y); i = s.idx(wx, wy)
                if i is not None: s.hit_h[i] = min(s.hit_h[i], h) if s.is_hit(i) else h
                s.disk(s.hit, wx, wy, RES*0.5, t); s.disk(s.seen, wx, wy, RES*0.5, tr)
            elif kind == "close":
                wx, wy = w(x, y); i = s.idx(wx, wy)
                if i is not None: s.hit_h[i] = 0.0
                s.disk(s.hit, wx, wy, RES*0.5, t); s.disk(s.seen, wx, wy, RES*0.5, tr)
        return ev
    def cell(s, x, y):
        i = s.idx(x, y)
        if i is None or s.seen[i] == NEVER: return 0
        near = s.pos is None or math.hypot(x - s.pos[0], y - s.pos[1]) <= s.keep_r
        if not near and s.travel - s.seen[i] > s.forget: return 0
        f, h, d, w_, c = s.floor[i], s.hit[i], s.drop[i], s.walked[i], s.clear[i]; free = max(f, w_)
        if d >= free and d >= h and d != NEVER: return 3
        if h != NEVER and h >= max(free, c): return 2
        if free != NEVER: return 1
        return 4

# plan.rs ports
def free_len(m, x, y, th, hw=0.13, look=1.0, dm=0.08, blind=0.3, bh=0.095):
    c, s = math.cos(th), math.sin(th); d = 0.0; wide = hw + dm
    while d <= look:
        o = -wide
        while o <= wide + 1e-9:
            v = m.cell(x + c*d - s*o, y + s*d + c*o); inner = abs(o) <= hw; bl = d < blind
            if v == 3: return max(d - dm, 0)
            if v == 2 and inner: return d
            if v == 0 and bl and abs(o) <= bh: return d
            if v in (0, 4) and not bl and inner: return d
            o += RES
        d += RES/2
    return look
def nearest(m, x, y, r):
    k = math.ceil(r/RES) + 1; h = SIDE*RES/2; ci, cj = math.floor((x+h)/RES), math.floor((y+h)/RES); best = None
    for dj in range(-k, k+1):
        for di in range(-k, k+1):
            ccx, ccy = (ci+di+.5)*RES - h, (cj+dj+.5)*RES - h
            if m.cell(ccx, ccy) not in (2, 3): continue
            ex = max(abs(ccx-x) - RES/2, 0); ey = max(abs(ccy-y) - RES/2, 0); d = math.hypot(ex, ey)
            if d < r and (best is None or d < best[0]): best = (d, math.atan2(ccy-y, ccx-x), ccx, ccy)
    return best
def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi
def escape(m, pose, gdir, r_out):
    nb = nearest(m, pose[0], pose[1], r_out)
    if nb is None: return None
    near, dr = nb[0], nb[1]; best = None
    for k in range(-6, 7):
        th = wrap(pose[2] + math.radians(5*k)); away = -math.cos(wrap(th - dr))
        if away < 0 or free_len(m, pose[0], pose[1], th, hw=0.095, look=0.15) < 0.15: continue
        v = away + 0.3*math.cos(wrap(th - gdir)) - 0.2*abs(wrap(th - pose[2]))
        if best is None or v > best[1]: best = (th, v)
    return near, dr, best, nb

if __name__ == "__main__":
    maps = {False: Map(False), True: Map(True)}
    rows = []; snaps = {}
    snap_t = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else []
    events = {False: [], True: []}
    for r in W:
        zs, sen, sh = frame(r); t = r["t"]; po = r["odom"]
        for k, m in maps.items():
            m.footprint(po, 0.09, t); m.sensor_h = sh
            for e in m.add_tof(zs, sen, po, t): events[k].append((t, e[0], e[1]))
        nh = sum(1 for z in zs if z[0] in ("hit", "close") and (z[0] == "close" or z[3] > 0.02))
        nf = sum(1 for z in zs if z[0] == "floor")
        ob = min([z[1] for z in zs if z[0] in ("hit", "close") and z[1] > 0 and abs(z[2]) <= 0.11] or [-1])
        rec = dict(t=t, nh=nh, nf=nf, ob=ob, lnh=r["n_hit"], lnf=r["n_floor"], lob=r["obst"])
        for k, m in maps.items():
            rec[f"fa{int(k)}"] = free_len(m, po[0], po[1], po[2])
            nb = nearest(m, po[0], po[1], 0.16)
            rec[f"near{int(k)}"] = nb[0] if nb else None
        rec["lfa"] = r["free_ahead"]; rec["mode"] = r["mode"][:60]
        rows.append(rec)
        for st in snap_t:
            if abs(t - st) < 0.04 and st not in snaps:
                snaps[st] = {k: (np.array([m.cell((i % SIDE + m.org[0] + .5)*RES - 5, (i // SIDE + m.org[1] + .5)*RES - 5) for i in range(SIDE*SIDE)], np.uint8), m.org, list(po), list(r["truth"])) for k, m in maps.items()}
    import pickle as pk
    pk.dump(dict(rows=rows, snaps=snaps, events=events), open(out, "wb"))
    print("saved", out, len(rows), "frames; snaps", list(snaps))
