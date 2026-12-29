"""falls_stair.py RUN.jsonl ...: per run: closest approach of the body centre to the truth stairwell (drop cells inside
the house box, as t5b/stairrisk.py), seconds walking (vx > 0.05) within 0.25 m of it - all / with |head j| > 0.3 - ,
seconds walking within 0.25 m in follow goals vs other goals, and the max |head j| while walking in non-follow goals;
fell = the run's log has FALLEN."""
import sys, json, os, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
for run in sys.argv[1:]:
    a = aoff = afol = aoth = 0.0; mn = 9.0; prev = None; hmax_nf = 0.0; nf_walk = 0.0; nf_off = 0.0; tmn = None
    for l in open(run):
        try: q = json.loads(l)
        except Exception: continue
        if "truth" not in q: continue
        x, y = q["truth"][:2]; d = float(dist[int((y - y0) / r), int((x - x0) / r)])
        t = q.get("sim_t"); f = q.get("follow") or {}
        h = ((f.get("head") or {}).get("j")) or 0.0
        if d < mn: mn, tmn = d, t
        walking = (q.get("vx") or 0) > 0.05
        if prev is not None:
            dt = min(t - prev, 0.5)
            fol = f.get("kind") == "follow"
            if walking and not fol:
                nf_walk += dt; hmax_nf = max(hmax_nf, abs(h))
                if abs(h) > 0.3: nf_off += dt
            if d < 0.25 and walking:
                a += dt
                if abs(h) > 0.3: aoff += dt
                if fol: afol += dt
                else: aoth += dt
        prev = t
    log = os.path.join(os.path.dirname(run), "log_" + os.path.basename(run).replace(".jsonl", ".txt"))
    fell = ("FALLEN" in open(log).read()) if os.path.exists(log) else "?"
    print(f"{os.path.basename(run):20s} closest {mn:.2f} m (t {tmn:.0f}) | walk <0.25 m {a:5.1f} s (head off {aoff:5.1f}, follow {afol:5.1f}, other {aoth:5.1f}) | non-follow walking {nf_walk:5.0f} s, |head|>0.3 {nf_off:4.1f} s, max {hmax_nf:.2f} | fell {fell}")
