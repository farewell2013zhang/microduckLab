"""escape_truth.py TAG...: for each Escape/TurnAway episode, the true clearance at its first frame (distance from the
trunk origin to the nearest static truth-occupied 1 cm cell, truth_map.npz occ; movables from .mov.jsonl as centre - 0.04 m) vs the
map's 'near'. An episode whose true clearance is > 0.20 m was started by an obstacle that is not there (ghost or
misplaced cell, or a movable). Prints counts, time, and the episodes with true clearance > 0.20 m."""
import json, re, sys, math, numpy as np, cv2
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g")
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"].astype(np.uint8); res, x0, y0 = float(T["res"]), float(T["x0"]), float(T["y0"])
dt = cv2.distanceTransform((occ == 0).astype(np.uint8), cv2.DIST_L2, 5) * res
def clear(x, y):
    j, i = int((y - y0) / res), int((x - x0) / res)
    return float(dt[j, i]) if 0 <= j < dt.shape[0] and 0 <= i < dt.shape[1] else 0.0
verbose = "-v" in sys.argv
for tag in [a for a in sys.argv[1:] if a != "-v"]:
    R = [json.loads(l) for l in open(G / f"{tag}.jsonl")]
    if not R: continue
    MV = [json.loads(l) for l in open(G / f"{tag}.mov.jsonl")] if (G / f"{tag}.mov.jsonl").exists() else []
    mst = np.array([m["sim_t"] for m in MV]) if MV else None
    def clear_all(r):
        c = clear(*r["truth"][:2])
        if MV:
            m = MV[int(np.argmin(abs(mst - r["sim_t"])))]["movables"]
            for q in m.values(): c = min(c, math.hypot(q[0] - r["truth"][0], q[1] - r["truth"][1]) - 0.04)
        return c
    eps = []; cur = None
    for r in R:
        e = r["mode"].startswith(("Escape", "TurnAway"))
        if e:
            if cur is None or r["t"] - cur[-1]["t"] > 0.65: cur = []; eps.append(cur)
            cur.append(r)
    rows = []
    for ep in eps:
        r = ep[0]; m = re.search(r"near: ([-\d.e]+)", r["mode"])
        c = clear_all(r); rows.append((r["t"], ep[-1]["t"] - r["t"], float(m.group(1)) if m else -1, c, min(clear_all(q) for q in ep)))
    far = [x for x in rows if x[3] > 0.20]
    tot = sum(x[1] for x in rows); tf = sum(x[1] for x in far)
    dur = R[-1]["t"]
    print(f"{tag:12s} episodes {len(rows):3d} ({tot:5.1f} s, {1000 * tot / dur:4.1f} s/1000s) | true clearance > 0.20 m at start: {len(far):3d} ({tf:5.1f} s) | median true clearance {np.median([x[3] for x in rows]) if rows else 0:.3f} | min clearance during episodes {min([x[4] for x in rows] or [9]):.3f}")
    if verbose:
        for x in far: print(f"   t {x[0]:7.1f} len {x[1]:4.1f} map near {x[2]:.3f} true {x[3]:.3f}")
