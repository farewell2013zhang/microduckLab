"""check/headsafe_cost.py: walking-time with the head command beyond / at the HEADSAFE walk limit (1.0 rad), and in t5c2 the
seconds the target was out of view only because of it (truth: not view-blocked, <= 20 m, |bearing| within 1.40 + 13.1 deg
but beyond 1.0 + 13.1 deg of the body axis, i.e. a 1.40 rad head could have had it)."""
import json, math, sys, numpy as np
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b"); import avoid as A
H = math.radians(13.1)
for tag, d in (("t5d", "t5/runs"), ("t5c2", "t5b/runs")):
    tot = {"walk_cmd>1.0": 0, "walk_cmd_at_1.0": 0, "lost_by_lim": 0, "turn_lost_by_1.2": 0}
    for s in range(8, 14):
        for mv in "lu":
            prev = None; acq = False
            for l in open(f"{d}/{tag}_{mv}_s{s}.jsonl"):
                try: r = json.loads(l)
                except Exception: continue
                f = r.get("follow")
                if not f: continue
                acq = acq or f.get("on")
                t = r["sim_t"]; dt = min(t - prev, 0.5) if prev is not None else 0; prev = t
                if not acq: continue
                hc = abs((f.get("head") or {}).get("cmd") or 0); act = f.get("act") or ""
                walk = act in ("Walk", "Retreat"); turn = act.startswith("Turn") or act == "Spin" or abs(r.get("vyaw") or 0) > 0.3
                b = abs(f.get("brg_t") or 0)
                if walk and hc > 1.02: tot["walk_cmd>1.0"] += dt
                if walk and abs(hc - 1.0) < 0.02: tot["walk_cmd_at_1.0"] += dt
                if not f["in_view"] and f.get("mover_w") and f["dist_t"] <= 20 and f.get("locked") is not None:
                    if walk and 1.0 + H < b <= 1.40 + H and not A.blocked(r["truth"][:2], f["mover_w"]): tot["lost_by_lim"] += dt
                    if turn and not walk and 1.2 + H < b <= 1.40 + H and not A.blocked(r["truth"][:2], f["mover_w"]): tot["turn_lost_by_1.2"] += dt
    print(tag, {k: round(v / 12, 1) for k, v in tot.items()}, "s/run")
