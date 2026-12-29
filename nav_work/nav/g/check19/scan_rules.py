"""scan_rules.py RUN...: how often two candidate guards would fire in normal (no-stress) runs.
In-place-turn frames: vx 0 and |vyaw| 0.8 (Turn / Look / explore spin / Reached+spin); episode = a run of such frames.
 SWAY  : local map (check15_replay, MAP_HIT_CONFIRM 0.5, footprint 0.09, from frame 0) nearest obstacle cell edge from
         the odom pose in [0.13, 0.16) m, i.e. turn_r +3 cm would newly stop the in-place turn.
 SLAM  : the SLAM grid (FINAL .slam.grid, house frame, proxy) has an obstacle cell edge < 0.13 m from nav.pose_h while the
         local planner allowed the turn (mode not Escape/TurnAway).
 SLAMW : the same SLAM test on Walk frames (vx > 0, mode Walk) - the s13 kind; it would switch Walk to Escape.
For each rule: episodes (or Walk frame runs) where it fires, and the min truth clearance (scorer box) over that
episode: < 1 cm = the guard was needed, >= 3 cm = probably a cost only."""
import json, sys, math, subprocess, numpy as np
H = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053"; sys.path.insert(0, H)
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"; D = G + "check19/"
B = "/Users/samsung-pc/MicroduckLab/nav_work/target_check/release/examples/check15_replay"
PY = "/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python"
runs = sys.argv[1:]; import os; ST = float(os.environ.get("SLAM_T", "0.13"))
sys.argv = ["x", "/dev/null"]; src = open(H + "/score_run.py").read().replace("R = [json.loads(l) for l in open(sys.argv[1])]", "R = []")
ns = {"__file__": H + "/score_run.py"}; exec(src[:src.index("clr = [clearance")], ns); cl = ns["clearance"]
for run in runs:
    L = open(G + run + ".jsonl").readlines()
    rep = D + f"scan_{run}_pose.txt"
    try:
        open(rep).close()
    except FileNotFoundError:
        subprocess.run(f"{PY} {D}feed2.py {run} {len(L)} 0 0 pose | {B} 0.5 0 0.09 > {rep}", shell=True, check=True)
    S, Q = {}, {}
    for l in open(rep):
        v = l.split()
        if v[0] == "S": S.setdefault(int(v[1]), []).append((float(v[2]), float(v[3])))
        else: Q[int(v[0])] = (float(v[1]), float(v[2]))
    b = open(G + run + ".jsonl.slam.grid", "rb").read(); nl = b.index(b"\n"); h = json.loads(b[:nl])
    g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h["h"], h["w"])
    jj, ii = np.where(g == 1); CX, CY = h["x0"] + (ii + .5) * h["res"], h["y0"] + (jj + .5) * h["res"]
    def snear(p):
        m = (np.abs(CX - p[0]) < .3) & (np.abs(CY - p[1]) < .3)
        if not m.any(): return 9.0
        ex = np.maximum(np.abs(CX[m] - p[0]) - h["res"] / 2, 0); ey = np.maximum(np.abs(CY[m] - p[1]) - h["res"] / 2, 0)
        return float(np.hypot(ex, ey).min())
    def lnear(k):
        if k not in Q: return 9.0
        px, py = Q[k]
        return min((math.hypot(max(abs(x - px) - .025, 0), max(abs(y - py) - .025, 0)) for x, y in S.get(k, [])), default=9.0)
    eps = {"SWAY": [], "SLAM": [], "SLAMW": []}; n_turn_ep = 0; n_walk = 0
    cur = {r: None for r in eps}; prev_turn = prev_walk = False
    cache = {}
    def clr(k):
        if k not in cache: cache[k] = cl(json.loads(L[k])["truth"], False)
        return cache[k]
    for k, l in enumerate(L):
        d = json.loads(l)
        md = d["mode"].split()[0]
        turn = d["vx"] == 0 and abs(abs(d["vyaw"]) - 0.8) < 1e-6 and md not in ("Escape", "TurnAway")
        walk = d["vx"] > 0 and md == "Walk"
        if turn and not prev_turn: n_turn_ep += 1
        n_walk += walk
        ph = (d.get("nav") or {}).get("pose_h")
        fire = {"SWAY": turn and 0.13 <= lnear(k) < 0.16,
                "SLAM": turn and ph is not None and snear(ph) < ST,
                "SLAMW": walk and ph is not None and snear(ph) < ST}
        for r in eps:
            seg_on = turn if r != "SLAMW" else walk
            if fire[r]:
                if cur[r] is None: cur[r] = [k, k, clr(k)]
                cur[r][1] = k; cur[r][2] = min(cur[r][2], clr(k))
            elif cur[r] is not None and not seg_on:
                eps[r].append(cur[r]); cur[r] = None
        prev_turn, prev_walk = turn, walk
    for r in eps:
        if cur[r] is not None: eps[r].append(cur[r])
    out = f"{run}: in-place-turn episodes {n_turn_ep}, walk frames {n_walk}"
    for r, E in eps.items():
        c = np.array([e[2] for e in E]) if E else np.array([])
        out += f"\n  {r:5s}: fires in {len(E)} episodes/runs ({sum(e[1]-e[0]+1 for e in E)} frames); min truth clr <1 cm: {int((c < .01).sum())}, 1-3 cm: {int(((c >= .01) & (c < .03)).sum())}, >=3 cm: {int((c >= .03).sum())}"
        out += "  needed at t=" + str([round(json.loads(L[e[0]])["t"], 1) for e in E if e[2] < .01])
    print(out, flush=True)
