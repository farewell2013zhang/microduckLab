"""t5/mover_linger.py SEED OUT.json [R] [V] [DUR]: design 055 T5 lingering mover for the 1 m / 1 min rule (4.7).
From the T4 leashed file t4/mover_l_sSEED.json (same start, 20 s boot wait, give-way grid): after the wait the mover
circles slowly (radius R 0.45 m, V 0.25 m/s) round a centre next to its start for DUR (90) s - it stays within 1 m the
whole time - then leashed legs (5 m) as T4. The circle is placed where every point on it is walkable."""
import sys, json, math
import numpy as np
seed, out = int(sys.argv[1]), sys.argv[2]
R = float(sys.argv[3]) if len(sys.argv) > 3 else 0.45
V = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
DUR = float(sys.argv[5]) if len(sys.argv) > 5 else 90.0
N = "/Users/samsung-pc/MicroduckLab/nav_work/nav"
m = json.load(open(f"{N}/t4/mover_l_s{seed}.json"))
g = m["grid"]; W = np.array([c == "1" for c in g["walk"]]).reshape(g["h"], g["w"])
walk = lambda x, y: 0 <= int((x - g["x0"]) / g["res"]) < g["w"] and 0 <= int((y - g["y0"]) / g["res"]) < g["h"] and W[int((y - g["y0"]) / g["res"]), int((x - g["x0"]) / g["res"])]
s = m["start"]
best = None
for d in np.arange(R, 1.51, 0.1):  # nearest walkable circle; a straight walkable lead-in from the start
    for k in range(16):
        a = 2 * math.pi * k / 16
        c = (s[0] + d * math.cos(a), s[1] + d * math.sin(a))
        e = (c[0] - R * math.cos(a), c[1] - R * math.sin(a))  # the circle point nearest the start
        if all(walk(c[0] + R * math.cos(b), c[1] + R * math.sin(b)) for b in np.linspace(0, 2 * math.pi, 72)) and \
           all(walk(s[0] + f * (e[0] - s[0]), s[1] + f * (e[1] - s[1])) for f in np.linspace(0, 1, 30)):
            best = (a, c, e); break
    if best: break
assert best, "no walkable circle near the start"
a0, c, e = best
ph0 = a0 + math.pi  # the lead-in ends on the circle at this angle from the centre
lead = math.hypot(e[0] - s[0], e[1] - s[1]) / V
ts, xs, ys = [0.0, 20.0], [s[0], s[0]], [s[1], s[1]]
if lead > 0.01:
    ts.append(20.0 + lead); xs.append(e[0]); ys.append(e[1])
w = V / R
for t in np.arange(0.2, DUR + 1e-6, 0.2):
    ts.append(20.0 + lead + t); xs.append(c[0] + R * math.cos(ph0 + w * t)); ys.append(c[1] + R * math.sin(ph0 + w * t))
m["t"], m["x"], m["y"] = ts, xs, ys
m["leash"] = 5.0
m["linger"] = {"centre": c, "r": R, "v": V, "t0": 20.0 + lead, "t1": 20.0 + lead + DUR}
json.dump(m, open(out, "w"))
print(out, "centre", c, "r", R, "laps", DUR * V / (2 * math.pi * R))
