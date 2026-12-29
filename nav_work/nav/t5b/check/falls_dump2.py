"""falls_dump2.py RUN.jsonl [WIN]: compact per-0.4 s dump of the last WIN s of a run: truth, distance of body centre to the
truth stairwell, follow act / planner mode, vx, vyaw, free_ahead, head j/cmd, ToF look bearing (mean bearing of all ToF
zone points, robot frame), NoFloor points (zd) total / those ahead (|y|<0.15, x>0), and whether any earlier zd point (world,
via truth pose) lay within 0.15 m of the final position (= the drop there had been sighted before)."""
import sys, json, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
def dd(x, y): return float(dist[int((y - y0) / r), int((x - x0) / r)])
R = []
for l in open(sys.argv[1]):
    try: R.append(json.loads(l))
    except Exception: pass
win = float(sys.argv[2]) if len(sys.argv) > 2 else 30
tend = R[-1]["sim_t"]; fin = R[-1]["truth"]
zdw = []  # (t, x, y)
first_seen = None
pt = -1
for q in R:
    tr = q["truth"]; tz = q.get("tofz") or {}
    c, s = math.cos(tr[2]), math.sin(tr[2])
    for x, y in tz.get("zd", []):
        wx, wy = tr[0] + c * x - s * y, tr[1] + s * x + c * y
        if first_seen is None and math.hypot(wx - fin[0], wy - fin[1]) < 0.25: first_seen = q["sim_t"]
    if q["sim_t"] < tend - win or q["sim_t"] - pt < 0.4: continue
    pt = q["sim_t"]
    f = q.get("follow") or {}; h = f.get("head") or {}
    pts = tz.get("zf", []) + tz.get("zd", []) + tz.get("zh", [])
    lb = math.degrees(math.atan2(sum(p[1] for p in pts), sum(p[0] for p in pts))) if pts else float("nan")
    zd = tz.get("zd", []); za = sum(1 for p in zd if p[0] > 0 and abs(p[1]) < 0.15)
    print(f"{q['sim_t']:7.2f} tr ({tr[0]:5.2f},{tr[1]:5.2f},{math.degrees(tr[2]):4.0f}) dst {dd(tr[0], tr[1]):.2f} {f.get('kind','-')}/{f.get('reason')} {f.get('act')} {str(q.get('mode'))[:14]:14s} "
          f"vx {q.get('vx', 0):.2f} vw {q.get('vyaw', 0):5.2f} fa {q.get('free_ahead', -1):.2f} hj {h.get('j', 0):5.2f} hc {h.get('cmd', 0):5.2f} tof {lb:5.0f}d zd {len(zd)}/{za} nofl {q.get('nofloor', -1):.2f}")
print("final", fin, "first NoFloor sighting within 0.25 m of the final spot at", first_seen, "run end", tend)
