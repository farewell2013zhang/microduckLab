"""ur_goals.py RUN...: goals whose target (map frame -> world via RUN.h2w) lies in the s11 upper-right room x 2.6..3.9, y 0.9..2.2; prints target, kind, result, try info, blocked lists near."""
import json, sys, numpy as np
for run in sys.argv[1:]:
    tx, ty, d = [float(v) for v in open(run + "L3.h2w").read().split(",")]
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    W = lambda p: (c * p[0] - s * p[1] + tx, s * p[0] + c * p[1] + ty)
    E = [json.loads(l) for l in open(run + "L3.explore.jsonl")]
    sel = {}
    for e in E:
        g = e["goal"]
        if "target" in e:
            sel[g] = e
            X, Y = W(e["target"])
            bl = [tuple(round(v, 2) for v in W(b[:2] if isinstance(b, list) else b)) for b in e.get("blocked", []) if isinstance(b, list)]
            blr = [b for b in bl if b[0] > 2.4 and b[1] > 0.7]
            if 2.6 < X < 3.9 and 0.9 < Y < 2.2 or blr:
                print(run, "goal", g, e["kind"], "target", (round(X, 2), round(Y, 2)), "t", round(e["t"], 1), "try", e.get("try"), "look", e.get("look_at"), "tight", e.get("tight"), "blocked_in_room", blr)
        elif "result" in e and g in sel:
            X, Y = W(sel[g]["target"])
            if 2.6 < X < 3.9 and 0.9 < Y < 2.2:
                print("   -> result", e["result"], "try_passed", e.get("try_passed"), "why", e.get("try_why"), "truth", [round(v, 2) for v in e["truth"][:2]])
