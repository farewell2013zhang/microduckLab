"""turn_sweep.py RUN K: truth clearance (scorer geometry, cm) of an in-place turn from the truth pose at all-line K,
CW and CCW, every 10 deg to 180 deg; also the TurnAway frames from K on."""
import json, sys, math
H = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"; sys.path.insert(0, H)
run, K = sys.argv[1], int(sys.argv[2]); G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
sys.argv = ["x", G + run + ".jsonl"]; src = open(H + "/score_run.py").read(); ns = {"__file__": H + "/score_run.py"}
exec(src[:src.index("clr = [clearance")], ns); cl = ns["clearance"]
L = open(G + run + ".jsonl").readlines(); d = json.loads(L[K]); x, y, th = d["truth"]
print(run, K, "t", round(d["t"], 2), d["mode"][:40], "vyaw", d["vyaw"], "truth", [round(v, 3) for v in d["truth"]], "clr now", round(100 * cl(d["truth"], False), 2))
for sgn, nm in ((1, "CCW"), (-1, "CW")):
    print(nm, " ".join(f"{a}:{100*cl([x, y, th + sgn*math.radians(a)], False):.1f}" for a in range(0, 181, 15)))
