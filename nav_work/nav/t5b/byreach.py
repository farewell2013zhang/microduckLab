"""t5b/byreach.py RUN.jsonl ...: follow-goal time by truth category (t4 budget rules) x what the robot did (act / search label / pv)."""
import sys, json, math
sys.argv_ = sys.argv
from importlib.machinery import SourceFileLoader
sf = SourceFileLoader("sf", "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/score_follow.py").load_module()
H = math.radians(13.1)
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run)]
    R = [r for r in R if r.get("follow") and r["follow"].get("kind") == "follow" and r["follow"].get("mover_w")]
    tab = {}
    for a, b in zip(R[:-1], R[1:]):
        fo = a["follow"]; d = min(b["sim_t"] - a["sim_t"], 0.5)
        blk = fo["dist_t"] > 20 or sf._blocked(a["truth"][:2], fo["mover_w"])
        cat = "in view" if fo["in_view"] else "blocked" if blk else "beyond" if abs(fo["brg_t"]) > 1.40 + H else "other"
        what = (fo.get("srch") or {}).get("lbl") or fo.get("act") or "-"
        if fo.get("act") == "Walk" and not fo.get("srch"): what = "Walk(vp)"
        tab.setdefault(what, {}).setdefault(cat, 0.0)
        tab[what][cat] += d
    T = sum(sum(v.values()) for v in tab.values())
    print(run.split("/")[-1], f"follow {T:.0f} s")
    for k, v in sorted(tab.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {k:10s} {sum(v.values()):6.0f} s  " + "  ".join(f"{c} {v.get(c, 0):5.0f}" for c in ("in view", "blocked", "beyond", "other")))
