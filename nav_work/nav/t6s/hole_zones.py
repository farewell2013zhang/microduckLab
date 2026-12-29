"""t6s/hole_zones.py RUN.jsonl ...: ToF zones whose truth-frame point lies inside the true stairwell (> D cm from its
edge): how many were Floor (zf), NoFloor (zd), Hit (zh), and Floor ones by horizontal range."""
import sys, json, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"]; r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
inside = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) * r  # distance into the hole
for run in sys.argv[1:]:
    c = {"zf": [0, 0, 0], "zd": [0, 0, 0], "zh": [0, 0, 0]}; rng = []
    for l in open(run):
        try: q = json.loads(l)
        except Exception: continue
        if not q.get("tofz") or not q.get("truth"): continue
        X, Y, TH = q["truth"]; cs, sn = math.cos(TH), math.sin(TH)
        for k in ("zf", "zd", "zh"):
            for zx, zy in q["tofz"][k]:
                wx, wy = X + cs * zx - sn * zy, Y + sn * zx + cs * zy
                jj, ii = int((wy - y0) / r), int((wx - x0) / r)
                if not (0 <= jj < m.shape[0] and 0 <= ii < m.shape[1]) or not m[jj, ii]: continue
                d = inside[jj, ii]
                b = 0 if d < 0.05 else (1 if d < 0.15 else 2)
                c[k][b] += 1
                if k == "zf" and d >= 0.05: rng.append(math.hypot(zx, zy))
    print(run.split("/")[-1], "inside hole by depth-into-hole <5cm/5-15cm/>15cm:", c, "floor-in-hole ranges p10/50/90:", np.percentile(rng, [10, 50, 90]).round(2).tolist() if rng else None)
