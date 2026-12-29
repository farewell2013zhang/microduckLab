"""t21 copy of t20/mover_t20.py; t20 copy (reads t21/mover_raw) of t9 copy (reads t11/mover_raw) of t8 copy of t4/mover_t4.py reading t8/mover_raw_sSEED.json (t2/mover_path.py SEED START output)."""
"""t4/mover_t4.py SEED OUT.json [LEASH_M] - design 055 T4 mover files for body_server (DUCK_SIM_MOVER).
Unleashed (no LEASH_M): the T3 path t3/mover_sSEED.json (same as T3) plus "grid" (walkable floor, clearance >= 0.15 m,
5 cm) so body_server gives way by walking round the robot ("detour") instead of passing through it after 4 s.
Leashed (LEASH_M, e.g. 5): same start and 20 s boot wait, then legs planned live in body_server: goals 1-6 m from
the mover and within LEASH_M of the robot (like t1/gen.py LEASH), 0.3-1.2 m/s, half of them followed by a 2-15 s stop."""
import sys, json
import numpy as np, cv2
seed, out = int(sys.argv[1]), sys.argv[2]
leash = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
N = "/Users/samsung-pc/MicroduckLab/nav_work/nav"
m = json.load(open(f"{N}/t26c/mover_raw_s{seed}.json"))
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, drop, r, x0, y0 = T["occ"].astype(bool), T["drop"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
dist = cv2.distanceTransform((~(occ | drop)).astype(np.uint8), cv2.DIST_L2, 5) * r
GR = 0.05
walk = cv2.resize((dist >= 0.15).astype(np.uint8), (int(9.0 / GR), int(7.0 / GR)), interpolation=cv2.INTER_NEAREST)
h, w = walk.shape
m["grid"] = {"res": GR, "x0": x0, "y0": y0, "w": w, "h": h, "walk": "".join("1" if v else "0" for v in walk.ravel())}
m["detour"] = True
if leash > 0:
    s = m["start"]
    m["t"], m["x"], m["y"] = [0.0, 20.0], [s[0], s[0]], [s[1], s[1]]
    m["leash"] = leash
json.dump(m, open(out, "w"))
print(out, "leash", leash, "start", m["start"], "grid", w, h, "walk share %.2f" % walk.mean())
