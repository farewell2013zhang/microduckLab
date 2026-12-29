"""draw_routes.py ROUTES.jsonl OUT.png: the routes from vnav's route_check on the truth map (2 px per cm).
Obstacles black, drops red, the planner's inflated no-go zone light grey, routes coloured per leg, goals numbered."""
import json, sys
import numpy as np, cv2
from pathlib import Path

H = Path(__file__).parent
T = np.load(H.parent / "design_053" / "truth_map.npz")
occ, drop, res, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
S = 1
img = np.full(occ.shape + (3,), 255, np.uint8)
# inflation for the eye (0.13 m obstacles, 0.21 m drops)
k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r / res) + 1,) * 2)
img[cv2.dilate(occ.astype(np.uint8), k(0.13)) > 0] = (215, 215, 215)
img[cv2.dilate(drop.astype(np.uint8), k(0.21)) > 0] = (215, 215, 235)
img[occ] = (0, 0, 0)
img[drop] = (0, 0, 220)
px = lambda q: (int((q[0] - x0) / res), int((q[1] - y0) / res))
L = [json.loads(l) for l in open(sys.argv[1])]
cols = [(200, 120, 0), (0, 160, 0), (180, 0, 180), (0, 140, 220), (120, 60, 0), (0, 100, 100), (200, 0, 60), (60, 60, 200), (0, 180, 120), (100, 0, 200)]
for r in L:
    if r["path"]:
        cv2.polylines(img, [np.array([px(q) for q in r["path"]], np.int32)], False, cols[r["leg"] % 10], 2)
    cv2.circle(img, px(r["to"]), 6, (0, 200, 255), -1)
img = img[::-1].copy()
for r in L:
    p = px(r["to"])
    cv2.putText(img, str(r["leg"]), (p[0] + 8, img.shape[0] - p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
cv2.imwrite(sys.argv[2], img)
print(sys.argv[2], img.shape)
