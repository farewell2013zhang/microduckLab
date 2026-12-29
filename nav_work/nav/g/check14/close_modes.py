"""close_modes.py: per run, frames with truth clearance < 2 cm (static obstacles, scorer geometry) grouped by the
planner mode, and for in-place turns (vx 0, |vyaw| 0.8) whether clearance fell over the next frame (turned into)."""
import json, sys, numpy as np
sys.argv = [sys.argv[0], "/dev/null"] + sys.argv[1:]
H = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"
sys.path.insert(0, H)
src = open(H + "/score_run.py").read()
cut = src.index("clr = [clearance")
runs = sys.argv[2:]
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
for run in runs:
    sys.argv[1] = G + run + ".jsonl"
    ns = {"__file__": H + "/score_run.py"}
    exec(src[:cut], ns)
    R = ns["R"]; cl = ns["clearance"]
    out = {}; into = [0, 0]; mins = {}
    prev = None
    for k, r in enumerate(R):
        md = r["mode"].split()[0]
        near = r["mode"].startswith(("TurnAway", "Escape", "Turn")) or True
        c = cl(r["truth"], False)
        if c < 0.02:
            out[md] = out.get(md, 0) + 1; mins[md] = min(mins.get(md, 9), c)
            if prev is not None and r["vx"] == 0 and abs(abs(r["vyaw"]) - 0.8) < 1e-6:
                into[0 if c < prev else 1] += 1
        prev = c
    print(run, "frames<2cm by mode", {k: (v, round(100 * mins[k], 1)) for k, v in out.items()}, "in-place turn frames <2cm: clearance fell", into[0], "rose", into[1], flush=True)
