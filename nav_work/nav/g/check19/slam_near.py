"""slam_near.py RUN K0 K1: per frame, plan::nearest-style cell-edge distance from the SLAM pose (nav.pose_h) to the
nearest obstacle cell of the FINAL SLAM grid (RUN.jsonl.slam.grid, house frame; proxy for the grid at the time),
next to the truth clearance (scorer box geometry) and the mode."""
import json, sys, math, numpy as np
H = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"; sys.path.insert(0, H)
run, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
sys.argv = ["x", "/dev/null"]; src = open(H + "/score_run.py").read().replace("R = [json.loads(l) for l in open(sys.argv[1])]", "R = []")
ns = {"__file__": H + "/score_run.py"}; exec(src[:src.index("clr = [clearance")], ns); cl = ns["clearance"]
b = open(G + run + ".jsonl.slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
jj, ii = np.where(g == 1); CX, CY = h["x0"] + (ii + .5) * h["res"], h["y0"] + (jj + .5) * h["res"]
def snear(p):
    ex = np.maximum(np.abs(CX - p[0]) - h["res"] / 2, 0); ey = np.maximum(np.abs(CY - p[1]) - h["res"] / 2, 0)
    return float(np.hypot(ex, ey).min())
L = open(G + run + ".jsonl").readlines()
for k in range(k0, k1 + 1):
    d = json.loads(L[k]); ph = (d.get("nav") or {}).get("pose_h")
    if ph is None: continue
    print(k, f"{d['t']:.2f}", d["mode"][:10], f"slam-grid nearest edge {100*snear(ph):.1f} cm | truth clearance {100*cl(d['truth'], False):.1f} cm")
