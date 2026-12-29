"""falls_glance.py RUN.jsonl ...: distance walked (truth, while vx > 0.05) since the last frame with |head j| < 0.3 (ToF
facing ahead); max over the run, max within 0.5 m of the truth stairwell, p95 over walking frames; and n_glance."""
import sys, json, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
for run in sys.argv[1:]:
    acc = 0.0; prev = None; mx = mxs = 0.0; vals = []; ng = None; where = None
    for l in open(run):
        try: q = json.loads(l)
        except Exception: continue
        if "truth" not in q: continue
        f = q.get("follow") or {}; h = abs(((f.get("head") or {}).get("j")) or 0.0); p = q["truth"]
        ng = (f.get("t5") or {}).get("n_glance", ng)
        if h < 0.3: acc = 0.0
        elif prev is not None and (q.get("vx") or 0) > 0.05:
            acc += math.hypot(p[0] - prev[0], p[1] - prev[1])
        if (q.get("vx") or 0) > 0.05:
            vals.append(acc); mx = max(mx, acc)
            d = float(dist[int((p[1] - y0) / r), int((p[0] - x0) / r)])
            if d < 0.5 and acc > mxs: mxs = acc; where = (round(p[0], 2), round(p[1], 2), round(d, 2), q["sim_t"])
        prev = p
    print(f"{run.split('/')[-1]:20s} walked with ToF off-axis since last |head|<0.3: max {mx:.2f} m, p95 {np.percentile(vals, 95) if vals else 0:.2f} m, max within 0.5 m of the stairwell {mxs:.2f} m at {where}; n_glance {ng}")
