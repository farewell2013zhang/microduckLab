"""make_goals.py SEED N OUT.json: a chain of N goal points for vnav-twin, starting near the duck's spawn (0, 0).
Each goal: a truth-free cell at least 0.25 m from any obstacle or drop, 1.0-2.5 m from the previous goal (any room)."""
import json, sys, numpy as np, cv2
from pathlib import Path
T = np.load(Path(__file__).with_name("truth_map.npz"))
bad = (T["occ"] | T["drop"]).astype(np.uint8)
res, x0, y0 = float(T["res"]), float(T["x0"]), float(T["y0"])
dist = cv2.distanceTransform(1 - bad, cv2.DIST_L2, 5) * res
ok = np.argwhere(dist >= 0.25)
rng = np.random.default_rng(int(sys.argv[1]))
prev, goals = np.array([0.05, 0.0]), []
while len(goals) < int(sys.argv[2]):
    j, i = ok[rng.integers(len(ok))]
    p = np.array([x0 + (i + 0.5) * res, y0 + (j + 0.5) * res])
    if 1.0 <= np.hypot(*(p - prev)) <= 2.5 and -4 < p[0] < 4 and -3 < p[1] < 3:
        goals.append([round(float(p[0]), 2), round(float(p[1]), 2)]); prev = p
json.dump({"seed": int(sys.argv[1]), "goals": goals}, open(sys.argv[3], "w")); print(goals)
