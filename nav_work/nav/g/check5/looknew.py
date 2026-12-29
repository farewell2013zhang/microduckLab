"""looknew.py RUN...: for each look/try goal: class of the look point and the try's beyond point in truth (outside the
house walls / inside a truth obstacle / on the visual-only bed footprint / free floor and its clearance), and the new
floor swept by the body during that goal (5 cm cells within 0.15 m of the true path never within 0.15 m before), m2."""
import json, sys, math, numpy as np, cv2
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, res, x0, y0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
dfree = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * res
def cls(p):
    if p is None: return "-"
    x, y = p
    if abs(x) > 3.97 or abs(y) > 2.97: return "OUTSIDE house"
    i, j = int((x - x0) / res), int((y - y0) / res)
    if occ[j, i]: return "in truth obstacle"
    if 1.65 <= x <= 2.75 and 1.15 <= y <= 1.95: return "on bed (truth)"
    return f"free, clearance {dfree[j, i]:.2f}"
for run in sys.argv[1:]:
    tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = math.radians(d); c, s = math.cos(th), math.sin(th)
    W = lambda p: (c * p[0] - s * p[1] + tx, s * p[0] + c * p[1] + ty)
    E = [json.loads(l) for l in open(G + run + ".explore.jsonl")]
    sel = {e["goal"]: e for e in E if "target" in e}
    R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
    seen = set(); new_by_goal = {}
    for r in R:
        x, y = r["truth"][:2]; cells = {(int(math.floor((x + dx) / 0.05)), int(math.floor((y + dy) / 0.05))) for dx in (-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15) for dy in (-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15) if dx * dx + dy * dy <= 0.0226}
        nw = cells - seen; seen |= cells; new_by_goal[r["goal"]] = new_by_goal.get(r["goal"], 0) + len(nw)
    print("==", run, "total swept", round(len(seen) * 0.0025, 1), "m2")
    for g, e in sel.items():
        if e["kind"] not in ("look", "try"): continue
        la = W(e["look_at"]) if e["look_at"] else None
        by = W(e["try"]["beyond"]) if e["try"] else None
        print(f" G{g} {e['kind']:4s} look_at ({la[0]:.2f},{la[1]:.2f}) [{cls(la)}]" + (f" beyond ({by[0]:.2f},{by[1]:.2f}) [{cls(by)}]" if by else "") + f" new swept this goal {new_by_goal.get(g,0)*0.0025:.2f} m2, next goal {new_by_goal.get(g+1,0)*0.0025:.2f} m2")
