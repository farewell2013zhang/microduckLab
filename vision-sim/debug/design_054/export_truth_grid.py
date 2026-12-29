"""export_truth_grid.py OUT.grid: the truth map (design_053/truth_map.npz, 1 cm) as a 5 cm grid for step A of
design 054 (route planning with a KNOWN map; later steps use the robot's own map).
Format: one JSON header line {"res","x0","y0","w","h"} then w*h bytes, row-major from y0 upwards:
0 floor, 1 obstacle (any 1 cm obstacle cell inside), 2 drop (any drop cell inside, obstacles win)."""
import json, sys
import numpy as np
from pathlib import Path

T = np.load(Path(__file__).parents[1] / "design_053" / "truth_map.npz")
occ, drop, res, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
k = 5
h, w = occ.shape[0] // k, occ.shape[1] // k
o = occ[:h * k, :w * k].reshape(h, k, w, k).any((1, 3))
d = drop[:h * k, :w * k].reshape(h, k, w, k).any((1, 3))
g = np.where(o, 1, np.where(d, 2, 0)).astype(np.uint8)
with open(sys.argv[1], "wb") as f:
    f.write((json.dumps({"res": res * k, "x0": x0, "y0": y0, "w": w, "h": h}) + "\n").encode())
    f.write(g.tobytes())
print(sys.argv[1], g.shape, "obstacle %.1f%%  drop %.1f%%" % (100 * (g == 1).mean(), 100 * (g == 2).mean()))
