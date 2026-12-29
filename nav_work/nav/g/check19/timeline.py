"""timeline.py RUN T0 T1: per frame (all lines, index k) t, mode, vx, vyaw, truth, odom, nav, obst, free_ahead,
truth clearance (scorer geometry, cm) and nearest static shape name."""
import json, sys, numpy as np
H = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"; sys.path.insert(0, H)
run, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
sys.argv = ["x", "/dev/null"]; src = open(H + "/score_run.py").read(); ns = {"__file__": H + "/score_run.py"}
src = src.replace("R = [json.loads(l) for l in open(sys.argv[1])]", "R = []")
exec(src[:src.index("clr = [clearance")], ns); SH, sd, body, near = ns["SH"], ns["sd"], ns["body"], ns["_near"]
for k, l in enumerate(open(G + run + ".jsonl")):
    d = json.loads(l)
    if not (t0 <= d["t"] <= t1): continue
    tr = d["truth"]; ctr = np.array(tr[:2])
    c = min(((sd(body(tr), P), n) for n, P, mv in SH if not mv and (np.hypot(*(P - ctr).T).min() < 1 or near(P, ctr))), default=(9, ""))
    nv = d.get("nav") or {}
    print(k, f"{d['t']:.2f}", d["mode"][:28], d["vx"], round(d["vyaw"], 2), "tr", [round(v, 3) for v in tr], "od", [round(v, 3) for v in d["odom"]],
          nv.get("kind"), "ph", [round(v, 3) for v in nv.get("pose_h", [])], "wp", [round(v, 3) for v in (nv.get("wp_h") or [])], "t/s", nv.get("tight"), nv.get("slow"),
          "obst", round(d["obst"], 3), "fa", round(d["free_ahead"], 3), f"clr {100*c[0]:.1f} {c[1]}")
