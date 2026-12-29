"""scan_dir.py MARGIN RUN...: candidate 'turn the free way' guard for Mode Turn episodes (vx 0, |vyaw| 0.8, mode Turn {heading}):
at the episode's first frame, plan::turn_free-style sweep of the body box (+MARGIN, cells the bare box already overlaps
ignored) against obstacle cells of the SLAM grid (FINAL .slam.grid, proxy) around nav.pose_h, in the commanded direction
over the commanded angle |e| and the other way over 2pi-|e|. FLIP: commanded way blocked, other way free -> turn the
other way. BOTH: both blocked (would need Escape/TurnAway). For FLIP/BOTH, the truth sweep (static in-place rotation
from the true pose, scorer box geometry, 10 deg steps) min clearance of the commanded and of the other direction."""
import json, sys, math, numpy as np
H = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"; sys.path.insert(0, H)
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
M = float(sys.argv[1]); runs = sys.argv[2:]
sys.argv = ["x", "/dev/null"]; src = open(H + "/score_run.py").read().replace("R = [json.loads(l) for l in open(sys.argv[1])]", "R = []")
ns = {"__file__": H + "/score_run.py"}; exec(src[:src.index("clr = [clearance")], ns); cl = ns["clearance"]
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
def hits(x, y, th, cx, cy, mg, r):
    fr, bk, hw = 0.075 + mg, 0.048 + mg, 0.071 + mg; c, s = math.cos(th), math.sin(th)
    bx = [(x + c * u - s * v, y + s * u + c * v) for u, v in ((-bk, -hw), (fr, -hw), (fr, hw), (-bk, hw))]
    lo_x, hi_x, lo_y, hi_y = cx - r / 2, cx + r / 2, cy - r / 2, cy + r / 2
    if all(p[0] < lo_x for p in bx) or all(p[0] > hi_x for p in bx) or all(p[1] < lo_y for p in bx) or all(p[1] > hi_y for p in bx): return False
    sq = [(lo_x, lo_y), (hi_x, lo_y), (hi_x, hi_y), (lo_x, hi_y)]
    for ax, ay, blo, bhi in ((c, s, -bk, fr), (-s, c, -hw, hw)):
        pr = [(p[0] - x) * ax + (p[1] - y) * ay for p in sq]
        if all(v < blo for v in pr) or all(v > bhi for v in pr): return False
    return True
def free_angle(cells, x, y, th, sgn, amax, r):
    cs = [(cx, cy, hits(x, y, th, cx, cy, M, r)) for cx, cy in cells if not hits(x, y, th, cx, cy, 0.0, r)]
    a = 0.0
    while a < amax:
        a = min(a + math.radians(5), amax)
        if any(hits(x, y, th + sgn * a, cx, cy, 0.0 if inm else M, r) for cx, cy, inm in cs): return a - math.radians(5)
    return amax
def truth_sweep(tr, sgn, amax):
    return min(cl([tr[0], tr[1], tr[2] + sgn * a], False) for a in np.append(np.arange(0, amax, math.radians(10)), amax))
tot = {"ep": 0, "flip": 0, "both": 0}
for run in runs:
    b = open(G + run + ".jsonl.slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
    g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"]); r = h["res"]
    jj, ii = np.where(g == 1); CX, CY = h["x0"] + (ii + .5) * r, h["y0"] + (jj + .5) * r
    prev = False; n = 0; flips, both = [], []
    for k, l in enumerate(open(G + run + ".jsonl")):
        d = json.loads(l)
        on = d["vx"] == 0 and abs(abs(d["vyaw"]) - 0.8) < 1e-6 and d["mode"].startswith("Turn {")
        if on and not prev:
            ph = (d.get("nav") or {}).get("pose_h")
            if ph is not None:
                n += 1
                tgt = float(d["mode"].split("heading:")[1].strip(" }"))
                e = wrap(tgt - d["odom"][2]); sgn = 1.0 if d["vyaw"] > 0 else -1.0
                amt = abs(e) if sgn * e > 0 else 2 * math.pi - abs(e)
                m = (np.abs(CX - ph[0]) < .25) & (np.abs(CY - ph[1]) < .25)
                cells = list(zip(CX[m], CY[m]))
                fa = free_angle(cells, ph[0], ph[1], ph[2], sgn, amt, r) if cells else amt
                if fa < amt - 1e-9:
                    fo = free_angle(cells, ph[0], ph[1], ph[2], -sgn, 2 * math.pi - amt, r)
                    tr = d["truth"]
                    rec = (round(d["t"], 1), round(math.degrees(amt)), round(100 * truth_sweep(tr, sgn, amt), 1), round(100 * truth_sweep(tr, -sgn, 2 * math.pi - amt), 1))
                    (flips if fo >= 2 * math.pi - amt - 1e-9 else both).append(rec)
        prev = on
    tot["ep"] += n; tot["flip"] += len(flips); tot["both"] += len(both)
    nf = sum(1 for f in flips if f[2] < 1.0); bad = sum(1 for f in flips if f[3] < f[2])
    print(f"{run}: Turn episodes {n}; FLIP {len(flips)} (commanded-way truth sweep <1 cm in {nf}; flip worse by truth in {bad}); BOTH {len(both)}")
    print("   FLIP (t, commanded deg, truth sweep commanded / other cm):", flips)
    print("   BOTH:", both)
print("TOTAL", tot)
