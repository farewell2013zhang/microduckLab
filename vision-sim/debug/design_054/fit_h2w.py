"""fit_h2w.py RUN.slam.json OUT.txt: least-squares rigid transform map (house) frame -> world from the map's final node
poses and their true poses (scoring only: puts the map, MCL estimates and goals into the world frame). Writes "x,y,deg"."""
import json, sys, numpy as np
N = [n for n in json.load(open(sys.argv[1]))["nodes"] if n["truth"]]
P = np.array([n["pose"][:2] for n in N]); T = np.array([n["truth"][:2] for n in N])
pm, tm = P.mean(0), T.mean(0)
U, _, Vt = np.linalg.svd((P - pm).T @ (T - tm))
R = (U @ Vt).T
if np.linalg.det(R) < 0:
    Vt[-1] *= -1; R = (U @ Vt).T
th = np.arctan2(R[1, 0], R[0, 0]); t = tm - R @ pm
res = np.hypot(*((P @ R.T + t) - T).T)
open(sys.argv[2], "w").write(f"{t[0]:.4f},{t[1]:.4f},{np.degrees(th):.3f}")
print(f"h2w {t[0]:.4f},{t[1]:.4f},{np.degrees(th):.3f}; node residual mean {100 * res.mean():.1f} cm max {100 * res.max():.1f} cm")
