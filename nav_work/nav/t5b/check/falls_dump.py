"""falls_dump.py RUN.jsonl: last 10 s before the end of a fallen run: truth, act, head, free_ahead, ToF summary, distance to the truth stairwell."""
import sys, json, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
def dd(x, y): return float(dist[int((y - y0) / r), int((x - x0) / r)])
def qyaw(q):
    w, x, y, z = q; return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
R = []
for l in open(sys.argv[1]):
    try: R.append(json.loads(l))
    except Exception: pass
tend = R[-1]["sim_t"]; win = float(sys.argv[2]) if len(sys.argv) > 2 else 10
for q in R:
    if q["sim_t"] < tend - win: continue
    f = q.get("follow") or {}; h = f.get("head") or {}; tr = q["truth"]; hd = q.get("head") or {}
    ty = qyaw(hd["tof_quat"]) if hd.get("tof_quat") else float("nan")
    tz = q.get("tofz") or {}
    print(f"{q['sim_t']:7.2f} tr {tr[0]:6.2f} {tr[1]:6.2f} {math.degrees(tr[2]):5.0f}d dstair {dd(tr[0], tr[1]):.2f} kind {f.get('kind')} rsn {f.get('reason')} fact {f.get('act')} mode {q.get('mode')} "
          f"vx {q.get('vx', 0):.2f} vyaw {q.get('vyaw', 0):.2f} fa {q.get('free_ahead', -1):.2f} head j {h.get('j')} cmd {h.get('cmd')} tofyaw-body {math.degrees((ty - tr[2] + math.pi) % (2*math.pi) - math.pi):5.0f}d "
          f"nf {q.get('n_nofloor')} nofl {q.get('nofloor', -1):.2f} flmin {q.get('floor_min', -1):.2f} nfl {q.get('n_floor')} zd {len(tz.get('zd', []))} zf {len(tz.get('zf', []))} glance {(f.get('t5') or {}).get('n_glance')}")
