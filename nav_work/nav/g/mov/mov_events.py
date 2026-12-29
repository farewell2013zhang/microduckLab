import json, sys, pickle, numpy as np
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053")
from geom2d import sd
SH = pickle.load(open("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl", "rb"))
MV = [(n, P) for n, P, mv in SH if mv]
BX = np.array([[-0.048, -0.071], [0.075, -0.071], [0.075, 0.071], [-0.048, 0.071]])
def body(tr):
    c, s = np.cos(tr[2]), np.sin(tr[2]); return np.array([[tr[0] + c*x - s*y, tr[1] + s*x + c*y] for x, y in BX])
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
    prev = False
    for r in R:
        tr = r["truth"]; hit = None
        for n, P in MV:
            if np.hypot(*(P.mean(0) - tr[:2])) < 0.6:
                d = sd(body(tr), P)
                if d < 0: hit = (n, round(100*d, 1))
        if hit and not prev:
            nv = r.get("nav") or {}
            print(run.split('/')[-1], round(r["t"], 1), hit, r["mode"][:20], nv.get("kind"), "goal", r["goal"], "truth", [round(x, 2) for x in tr], "obst", round(r["obst"], 2), "fa", r["free_ahead"])
        prev = bool(hit)
print([(n, P.mean(0).round(2), np.ptp(P, 0).round(2)) for n, P in MV])
