"""looks.py RUN...: every look / try goal with world points (via .h2w), result, and what came next: the next goal's
n_frontiers (reachable) / n_unreachable, and whether the next frontier targets lie within 1.2 m of the look point."""
import json, sys, math
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
for run in sys.argv[1:]:
    tx, ty, d = map(float, open(G + run + ".h2w").read().split(",")); th = math.radians(d); c, s = math.cos(th), math.sin(th)
    W = lambda p: (round(c * p[0] - s * p[1] + tx, 2), round(s * p[0] + c * p[1] + ty, 2))
    E = [json.loads(l) for l in open(G + run + ".explore.jsonl")]
    sel = [e for e in E if "target" in e]; res = {e["goal"]: e for e in E if "result" in e}
    nl = nt = 0; print("==", run)
    for i, e in enumerate(sel):
        if e["kind"] not in ("look", "try"): continue
        nl += e["kind"] == "look"; nt += e["kind"] == "try"
        r = res.get(e["goal"], {})
        nx = sel[i + 1] if i + 1 < len(sel) else None
        la = W(e["look_at"]) if e["look_at"] else None
        near = []
        if nx and la:
            near = [W(f["target"]) for f in nx["frontiers"] if math.hypot(W(f["target"])[0] - la[0], W(f["target"])[1] - la[1]) < 1.2]
        extra = f" gap {e['try']['gap']:.2f} beyond {W(e['try']['beyond'])}" if e["try"] else ""
        print(f" G{e['goal']} t={e['t']:.0f} {e['kind']} at {la}{extra} from {W(e['pose'])} nunr {e['n_unreachable']} -> {r.get('result')} {r.get('try_why','')} passed={r.get('try_passed')} end {[round(v,2) for v in r.get('truth',[0,0])[:2]]}"
              + (f" | next G{nx['goal']} {nx['kind']} nfr {nx['n_frontiers']} nunr {nx['n_unreachable']} frontiers near look {near}" if nx else ""))
    print(f"  looks {nl}, tries {nt}")
