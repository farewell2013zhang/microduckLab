"""t6b/bias.py RUN.jsonl...: believed drop distance (ds.d) minus truth distance to the stairwell, frames with truth < 0.6 m"""
import sys, json, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
D = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
for f in sys.argv[1:]:
    b = []
    for l in open(f):
        try: q = json.loads(l)
        except: continue
        d = q.get("ds"); tr = q.get("truth")
        if not d or not tr or d["d"] < 0: continue
        td = float(D[int((tr[1] - y0) / r), int((tr[0] - x0) / r)])
        if td < 0.6: b.append(d["d"] - td)
    b = np.array(b)
    if len(b): print(f, len(b), "bias median %.3f p90 %.3f max %.3f" % (np.median(b), np.percentile(b, 90), b.max()))
