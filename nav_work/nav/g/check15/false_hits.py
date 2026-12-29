"""false_hits.py RUN...: logged ToF obstacle points (tofz zh, what SLAM/map got) placed with the TRUTH pose; share more
than 5 cm from truth-occupied space, overall and per 60 s, and its correlation with |tilt_est| (pitch)."""
import json, math, sys, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
dist = cv2.distanceTransform((occ == 0).astype(np.uint8), cv2.DIST_L2, 5) * res
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
for run in sys.argv[1:]:
    tot = fal = 0; per = {}; rows = []
    for l in open(G + run + ".jsonl"):
        if not l.startswith('{"d_odom'): continue
        d = json.loads(l); z = (d.get("tofz") or {}).get("zh", [])
        x, y, th = d["truth"]; c, s = math.cos(th), math.sin(th); f = 0; n = 0
        for px, py in z:
            if math.hypot(px, py) < 0.10: continue
            wx, wy = x + c * px - s * py, y + s * px + c * py
            a, b = int((wy - y0) / res), int((wx - x0) / res)
            if not (0 <= a < occ.shape[0] and 0 <= b < occ.shape[1]): continue
            n += 1; f += dist[a, b] > 0.05
        tot += n; fal += f; w = int(d["t"] // 60); p = per.setdefault(w, [0, 0]); p[0] += n; p[1] += f
        te = d.get("tilt_est") or [0, 0]; rows.append((abs(te[0]), n, f))
    R = np.array(rows)
    q = np.quantile(R[:, 0], [0.5]) [0]
    lo, hi = R[R[:, 0] <= q], R[R[:, 0] > q]
    print(f"{run}: zh points {tot}, false(>5cm) {fal} = {100*fal/max(tot,1):.1f}%  per60s " + " ".join(f"{k*60}:{100*v[1]/max(v[0],1):.0f}%" for k, v in sorted(per.items()))
          + f" | |tilt_est| <= median {np.degrees(q):.2f} deg: {100*lo[:,2].sum()/max(lo[:,1].sum(),1):.1f}%  above: {100*hi[:,2].sum()/max(hi[:,1].sum(),1):.1f}%")
