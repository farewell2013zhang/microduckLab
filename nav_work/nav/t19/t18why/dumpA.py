# dump nav-log rows in a time window: python dumpA.py TAG T0 T1 [step]
import sys, json, numpy as np
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t8")
R = "/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/"
tag, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); st = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 1
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
import cv2
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
DIST = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
def dd(x, y):
    jj, ii = int((y - y0) / r), int((x - x0) / r)
    return float(DIST[jj, ii]) if 0 <= jj < DIST.shape[0] and 0 <= ii < DIST.shape[1] else 9.0
rows = []
for l in open(R + tag + ".jsonl"):
    if '"d_odom"' not in l[:20000]: continue
    d = json.loads(l)
    if d.get("sim_t") is None or not (t0 <= d["sim_t"] <= t1): continue
    rows.append(d)
if "--keys" in sys.argv:
    d = rows[-1]; print(json.dumps({k: d[k] for k in ("follow", "nav", "head", "tilt_est", "d_odom")}, default=str)[:3000]); sys.exit()
for d in rows[::st]:
    fo = d.get("follow") or {}; re_ = fo.get("real") or {}; tr = d["truth"]; h = d.get("head") or {}
    print(f"{d['sim_t']:7.2f} {d['mode'][:28]:28s} vx={d['vx']:+.2f} vy={d.get('vy',0) or 0:+.2f} vyaw={d['vyaw']:+.2f} "
          f"tr=({tr[0]:+.2f},{tr[1]:+.2f},{tr[2]:+.2f}) drop={dd(tr[0],tr[1]):.2f} act={fo.get('act')} kind={fo.get('kind')} lock={fo.get('locked')} iv={fo.get('in_view')} "
          f"trk={re_.get('trk')} used={re_.get('used')} rid={re_.get('id')} hit={d['n_hit']} L={d['left']} Rr={d['right']} fa={d['free_ahead']} fl={d['floor']} nof={d['nofloor']} tilt={d.get('tilt_est')} hh={h.get('now_h')}")
