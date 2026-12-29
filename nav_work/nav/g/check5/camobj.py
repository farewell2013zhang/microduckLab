"""camobj.py RUN OBJ T0 T1 [R]: per camera row (true pose) in wall time [T0,T1]: thing points within R (default
0.06 m) of the object's current centre, and floor segments passing within 0.03 m of the centre (camera says floor on it)."""
import json, sys, numpy as np
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run, obj, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); rr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.06
R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
st = np.array([r["sim_t"] for r in R])
M = [json.loads(l) for l in open(G + run + ".mov.jsonl")]; mt = np.array([m["sim_t"] for m in M])
def segd(p, a, b):
    ab = b - a; t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1); return np.hypot(*(a + t * ab - p))
tot_t = tot_f = rows = 0
for line in open(G + run + ".floor.txt"):
    v = line.split(); ts = float(v[0]); k = int(np.argmin(abs(st - ts)))
    if not (t0 <= R[k]["t"] <= t1): continue
    q0 = np.array(M[min(np.searchsorted(mt, ts), len(M) - 1)]["movables"][obj])
    tx, ty, th = R[k]["truth"][:3]; c, s = np.cos(th), np.sin(th)
    tw = lambda x, y: np.array([tx + c * x - s * y, ty + s * x + c * y])
    nn = int(v[1]); a = np.array(v[2:2 + 4 * nn], float).reshape(-1, 4)
    nf = sum(segd(q0, tw(*x[:2]), tw(*x[2:])) < 0.03 for x in a)
    nt = 0
    if len(v) > 2 + 4 * nn:
        mm = int(v[2 + 4 * nn]); q = np.array(v[3 + 4 * nn:3 + 4 * nn + 2 * mm], float).reshape(-1, 2)
        nt = sum(np.hypot(*(tw(*p) - q0)) < rr for p in q)
    d = np.hypot(tx - q0[0], ty - q0[1])
    rows += 1; tot_t += nt > 0; tot_f += nf > 0
    if nt or nf: print(f"t {R[k]['t']:.1f} dist {d:.2f} thing_pts {nt} floor_segs_over_it {nf}")
print(f"{run} {obj} t {t0}-{t1}: camera rows {rows}, rows with thing pts near {tot_t}, rows with floor over it {tot_f}")
