"""draw_replay.py PKL OUT.png: replayed local map (keep off | keep on) at each snapshot time, 0.6 m around the robot.
Map cells placed with the frame's odom->truth offset (heading offset 0 in this run); truth occupancy drawn as a
hatched outline so the map colours stay visible; footprint (truth) at the snapshot; red X = cells that differ."""
import pickle, sys, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"]; res, x0, y0 = float(T["res"]), float(T["x0"]), float(T["y0"])
d = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2]
col = {0: (255, 255, 255), 1: (150, 230, 150), 2: (230, 120, 40), 3: (230, 0, 230), 4: (215, 245, 215)}
half, S = 0.35, 8  # px per cm
N = int(2 * half * 100 * S)
panels = []
for st, v in sorted(d["snaps"].items()):
    row = []
    cm = {}
    for k in (False, True):
        cells, org, po, tr = v[k]; cm[k] = cells
    for k in (False, True):
        cells, org, po, tr = v[k]
        cx, cy = tr[0], tr[1]; dx, dy = tr[0] - po[0], tr[1] - po[1]
        px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
        img = np.full((N, N, 3), 255, np.uint8)
        for idx in np.nonzero((cells > 0) | (cm[not k] > 0))[0]:
            i, j = idx % 200, idx // 200
            xa, ya = (i + org[0]) * 0.05 - 5 + dx, (j + org[1]) * 0.05 - 5 + dy
            if abs(xa - cx) > half + .05 or abs(ya - cy) > half + .05: continue
            cv2.rectangle(img, px(xa, ya + .05), px(xa + .05, ya), col[int(cells[idx])], -1)
            cv2.rectangle(img, px(xa, ya + .05), px(xa + .05, ya), (190, 190, 190), 1)
            if cells[idx] != cm[not k][idx]:
                a, b = px(xa, ya + .05), px(xa + .05, ya); cv2.line(img, a, b, (0, 0, 255), 2); cv2.line(img, (a[0], b[1]), (b[0], a[1]), (0, 0, 255), 2)
        # truth occupancy: dark hatch
        for yy in np.arange(cy - half, cy + half, .01):
            for xx in np.arange(cx - half, cx + half, .01):
                a, b = int((yy - y0) / res), int((xx - x0) / res)
                if 0 <= a < occ.shape[0] and 0 <= b < occ.shape[1] and occ[a, b]:
                    p = px(xx, yy + .01)
                    if (p[0] // S + p[1] // S) % 3 == 0: cv2.rectangle(img, p, (p[0] + S - 1, p[1] + S - 1), (0, 0, 0), -1)
        th = tr[2]; c, s = math.cos(th), math.sin(th)
        B = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
        cv2.polylines(img, [np.array([px(cx + c * x - s * y, cy + s * x + c * y) for x, y in B], np.int32)], True, (0, 0, 200), 2)
        cv2.arrowedLine(img, px(cx, cy), px(cx + .12 * c, cy + .12 * s), (0, 0, 200), 2)
        cv2.circle(img, px(cx, cy), int(0.13 * 100 * S), (0, 120, 255), 1)  # turn_r
        cv2.putText(img, f"t={st:.2f} replay keep={'ON' if k else 'off'}", (5, 20), 0, 0.6, (0, 0, 0), 2)
        cv2.line(img, (10, N - 15), (10 + 10 * S, N - 15), (0, 0, 0), 3); cv2.putText(img, "10 cm", (10, N - 22), 0, .5, (0, 0, 0), 1)
        row.append(img)
    panels.append(np.hstack(row + [np.full((N, 6, 3), 0, np.uint8)]))
cv2.imwrite(out, np.vstack(panels)); print(out, len(panels))
