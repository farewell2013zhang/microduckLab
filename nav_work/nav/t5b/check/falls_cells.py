"""falls_cells.py RUN.jsonl: approximate the local map's view of the truth stairwell at the moment the robot first came
within 0.10 m (body centre) of it on the final approach. ToF zone points (robot frame) are projected with the TRUTH pose
into 5 cm world cells; per cell the last floor landing (zf) and the NoFloor sightings (zd). A cell counts as a confirmed
drop if >= 3 zd frames within 2 s with no floor landing after them (DROP_CONFIRM_N / _S, map.rs:26-27). Reported for the
truth drop cells within 0.45 m ahead (+-0.15 m) of the robot heading: how many were never seen, last seen as floor, or
confirmed drop, and the age of the last sighting."""
import sys, json, math, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
def dd(x, y): return float(dist[int((y - y0) / r), int((x - x0) / r)])
def isdrop(x, y): return bool(m[int((y - y0) / r), int((x - x0) / r)])
G = 0.05
R = []
for l in open(sys.argv[1]):
    try: R.append(json.loads(l))
    except Exception: pass
# final approach: last frame index where dst >= 0.3 before the end, then first frame after with dst < 0.10
k_end = len(R) - 1
k = k_end
while k > 0 and dd(*R[k]["truth"][:2]) < 0.3: k -= 1
ke = k
while ke < k_end and dd(*R[ke]["truth"][:2]) >= 0.10: ke += 1
te = R[ke]["sim_t"]
fl = {}; dr = {}
for q in R[:ke + 1]:
    tr = q["truth"]; tz = q.get("tofz") or {}; c, s = math.cos(tr[2]), math.sin(tr[2])
    seen = set()
    for x, y in tz.get("zf", []):
        cell = (math.floor((tr[0] + c * x - s * y) / G), math.floor((tr[1] + s * x + c * y) / G)); fl[cell] = q["sim_t"]
    for x, y in tz.get("zd", []):
        cell = (math.floor((tr[0] + c * x - s * y) / G), math.floor((tr[1] + s * x + c * y) / G))
        if cell in seen: continue
        seen.add(cell); dr.setdefault(cell, []).append(q["sim_t"])
tr = R[ke]["truth"]; c, s = math.cos(tr[2]), math.sin(tr[2])
cnt = {"never": 0, "floor": 0, "drop_conf": 0, "drop_unconf": 0}; ages = []
cells = set()
for a in np.arange(0.0, 0.46, 0.025):
    for o in np.arange(-0.15, 0.151, 0.025):
        x, y = tr[0] + c * a - s * o, tr[1] + s * a + c * o
        if isdrop(x, y): cells.add((math.floor(x / G), math.floor(y / G)))
for cell in cells:
    lf = fl.get(cell, -1e9); ds = [t for t in dr.get(cell, []) if t > lf]
    conf = any(sum(1 for u in ds if 0 <= u - t0 <= 2.0) >= 3 for t0 in ds)
    if conf: cnt["drop_conf"] += 1; ages.append(te - max(ds))
    elif ds: cnt["drop_unconf"] += 1; ages.append(te - max(ds))
    elif lf > -1e9: cnt["floor"] += 1; ages.append(te - lf)
    else: cnt["never"] += 1
f = R[ke].get("follow") or {}
print(f"{sys.argv[1].split('/')[-1]}: edge reached t={te:.2f} at ({tr[0]:.2f},{tr[1]:.2f}) hdg {math.degrees(tr[2]):.0f}d head {((f.get('head') or {}).get('j'))} "
      f"fa {R[ke].get('free_ahead')} act {f.get('act')} reason {f.get('reason')}; truth drop cells 0-0.45 m ahead: {len(cells)} -> {cnt}, "
      f"median age of last sighting {np.median(ages) if ages else float('nan'):.1f} s; fell at t={R[-1]['sim_t']:.2f}")
