"""t6s/fall_diag.py RUN.jsonl [T_ONSET]: diagnose a stairwell fall (or near miss) from the run log.
Onset = first frame whose truth trunk centre is within 0.03 m of (or over) a truth drop cell inside the house, else
the closest approach. Prints the last 3 s before onset every 0.25 s: truth drop distance, body yaw, head joint, the
ToF / camera direction (body + head) and its angle off the walking direction, planner act, follow act, free_ahead,
vx / vyaw, live missing-floor count. Then an emulated local map (odometry frame, 5 cm, floor / drop / walked
stamps, path-length forgetting 3 m, keep 0.5 m; drop sightings counted without the 3-frame confirm = optimistic)
at onset: drop cells within 0.6 m of the robot, and what the truth drop cells within 0.4 m of the robot were in
that map (free / drop / unknown). Also: when the ToF last looked (beam landing) within 0.3 m of the onset point."""
import sys, json, math
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
DIST = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
dj, di = np.nonzero(m); DX = x0 + (di + .5) * r; DY = y0 + (dj + .5) * r
def dd(x, y):
    jj, ii = int((y - y0) / r), int((x - x0) / r)
    if not (0 <= jj < DIST.shape[0] and 0 <= ii < DIST.shape[1]): return 9.0
    return float(DIST[jj, ii])
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
run = sys.argv[1]
R = []
for l in open(run):
    try: R.append(json.loads(l))
    except Exception: pass
R = [q for q in R if q.get("truth")]
ds = [dd(*q["truth"][:2]) for q in R]
if len(sys.argv) > 2:
    k_on = min(range(len(R)), key=lambda k: abs(R[k]["sim_t"] - float(sys.argv[2])))
else:
    k_on = next((k for k, d in enumerate(ds) if d < 0.03), int(np.argmin(ds)))
t_on = R[k_on]["sim_t"]
print(f"== {run.split('/')[-1]}: onset frame {k_on} t={t_on:.2f} truth {np.round(R[k_on]['truth'], 3).tolist()} drop dist {ds[k_on]:.3f}; min drop dist in run {min(ds):.3f}; frames {len(R)}")
lt = -9
print(" t     dDrop  yaw   head_j  tof_dir  off_walk  planner              follow(act/reason)          fa    vx    vyaw  nofl  n_zd  goal_kind")
for k in range(len(R)):
    q = R[k]; t = q["sim_t"]
    if t < t_on - 15.0 or k > k_on: continue
    if t - lt < (0.25 if t > t_on - 3.0 else 1.0) and k != k_on: continue
    lt = t
    f = q.get("follow") or {}; h = (f.get("head") or {}).get("j", 0.0); th = q["truth"][2]
    nz = len((q.get("tofz") or {}).get("zd") or [])
    walkdir = th if (q.get("vx") or 0) > 0.05 else float('nan')
    print(f"{t:6.2f} {ds[k]:5.2f} {th:5.2f} {h:6.2f} {wrap(th + h):7.2f} {abs(h):7.2f}   {str(q.get('mode'))[:20]:20s} {str(f.get('act'))[:10]:10s}/{str(f.get('reason'))[:14]:14s} {q.get('free_ahead', -1):5.2f} {q.get('vx') or 0:5.2f} {q.get('vyaw') or 0:5.2f} {q.get('nofloor', -1):5.2f} {nz:4d}  {(q.get('nav') or {}).get('kind')}")
# emulated local map in the odometry frame
RES = 0.05
fl, dr, wk, seen, land = {}, {}, {}, {}, {}
travel = 0.0; prev = None; last_look = None
on = R[k_on]; ox, oy, oth = on["odom"]; tx, ty, tth = on["truth"]
def o2t(px, py):  # odometry point -> truth via the onset frame's transform
    a = tth - oth; c, s = math.cos(a), math.sin(a)
    dx, dy = px - ox, py - oy
    return tx + c * dx - s * dy, ty + s * dx + c * dy
def t2o(px, py):
    a = oth - tth; c, s = math.cos(a), math.sin(a)
    dx, dy = px - tx, py - ty
    return ox + c * dx - s * dy, oy + s * dx + c * dy
def disk(D, x, y, rad, v):
    kk = int(math.ceil(rad / RES))
    ci, cj = math.floor(x / RES), math.floor(y / RES)
    for a in range(-kk, kk + 1):
        for b in range(-kk, kk + 1):
            if (a * a + b * b) * RES * RES <= rad * rad + 1e-9 or (a == 0 and b == 0):
                D[(ci + a, cj + b)] = v
step = math.radians(45 / 8)
for k in range(k_on + 1):
    q = R[k]; t = q["sim_t"]; px, py, pth = q["odom"]
    if prev is not None: travel += math.hypot(px - prev[0], py - prev[1])
    prev = (px, py)
    disk(wk, px, py, 0.09, t); disk(seen, px, py, 0.09, travel)
    z = q.get("tofz") or {}
    c, s = math.cos(pth), math.sin(pth)
    for (zx, zy) in z.get("zf") or []:
        wx, wy = px + c * zx - s * zy, py + s * zx + c * zy
        rad = min(max(0.5 * step * math.hypot(zx, zy), RES * .5), 0.08)
        disk(fl, wx, wy, rad, t); disk(seen, wx, wy, rad, travel); land[(math.floor(wx / RES), math.floor(wy / RES))] = t
        txx, tyy = q["truth"][0] + math.cos(q["truth"][2]) * zx - math.sin(q["truth"][2]) * zy, q["truth"][1] + math.sin(q["truth"][2]) * zx + math.cos(q["truth"][2]) * zy
        if math.hypot(txx - on["truth"][0], tyy - on["truth"][1]) < 0.3: last_look = t
    for (zx, zy) in z.get("zd") or []:
        wx, wy = px + c * zx - s * zy, py + s * zx + c * zy
        rad = min(max(0.5 * step * math.hypot(zx, zy), RES * .5), 0.08)
        disk(dr, wx, wy, rad, t); disk(seen, wx, wy, rad, travel)
        txx, tyy = q["truth"][0] + math.cos(q["truth"][2]) * zx - math.sin(q["truth"][2]) * zy, q["truth"][1] + math.sin(q["truth"][2]) * zx + math.cos(q["truth"][2]) * zy
        if math.hypot(txx - on["truth"][0], tyy - on["truth"][1]) < 0.3: last_look = t
NEG = -1e9
def cell(x, y):
    key = (math.floor(x / RES), math.floor(y / RES))
    if key not in seen: return "unknown"
    if math.hypot(x - ox, y - oy) > 0.5 and travel - seen[key] > 3.0: return "forgotten"
    f = max(fl.get(key, NEG), wk.get(key, NEG)); d = dr.get(key, NEG)
    if d > NEG and d >= f: return "drop"
    if f > NEG and wk.get(key, NEG) >= f: return "free(walked)"
    if f > NEG and land.get(key, NEG) >= f - 1e-6: return "free(landed)"
    if f > NEG: return "free(smear)"
    return "clear?"
# drop cells near the robot in the map
near = []
for key in dr:
    cx, cy = (key[0] + .5) * RES, (key[1] + .5) * RES
    dist = math.hypot(cx - ox, cy - oy)
    if dist < 0.6 and cell(cx, cy) == "drop": near.append(dist)
print(f"emulated local map at onset: drop cells within 0.6 m: {len(near)}, nearest {min(near) if near else float('nan'):.2f} m; drop sightings ever: {len(dr)} cells; travel {travel:.1f} m")
cnt = {}
sel = (np.hypot(DX - tx, DY - ty) < 0.4)
for x, y in zip(DX[sel][::4], DY[sel][::4]):
    c_ = cell(*t2o(x, y)); cnt[c_] = cnt.get(c_, 0) + 1
print(f"truth drop points within 0.4 m of the robot, as the map held them: {cnt}")
print(f"last ToF landing (floor or missing floor) within 0.3 m of the onset point: {('%.1f s before' % (t_on - last_look)) if last_look else 'never'}")
# time the drop was last seen as drop anywhere within 1 m of onset (truth frame)
lastd = None
for k in range(k_on + 1):
    q = R[k]; z = q.get("tofz") or {}; T_ = q["truth"]
    for (zx, zy) in z.get("zd") or []:
        txx, tyy = T_[0] + math.cos(T_[2]) * zx - math.sin(T_[2]) * zy, T_[1] + math.sin(T_[2]) * zx + math.cos(T_[2]) * zy
        if dd(txx, tyy) < 0.05 and math.hypot(txx - tx, tyy - ty) < 1.0: lastd = q["sim_t"]
print(f"last missing-floor zone on the true stairwell within 1 m of onset: {('%.1f s before' % (t_on - lastd)) if lastd else 'never'}")
