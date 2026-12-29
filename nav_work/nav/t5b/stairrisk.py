"""t5b/stairrisk.py RUN.jsonl ...: seconds the robot body centre was within 0.25 m of the stairwell (truth drop cells
inside the house) while walking (vx > 0.05) with |head| > 0.3 rad (ToF not facing ahead), and the closest approach."""
import sys, json, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
for run in sys.argv[1:]:
    a = 0.0; mn = 9.0; prev = None
    for l in open(run):
        try: q = json.loads(l)
        except Exception: continue
        x, y = q["truth"][:2]; d = float(dist[int((y - y0) / r), int((x - x0) / r)])
        mn = min(mn, d); t = q.get("sim_t"); h = (((q.get("follow") or {}).get("head")) or {}).get("j", 0.0)
        if prev is not None and d < 0.25 and (q.get("vx") or 0) > 0.05 and abs(h) > 0.3: a += min(t - prev, 0.5)
        prev = t
    print(f"{run.split('/')[-1]:22s} walking near the stairwell head off-axis {a:5.1f} s, closest {mn:.2f} m")
