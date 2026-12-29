"""t6s/droprisk.py RUN.jsonl ...: stairwell exposure per run (truth): min distance trunk centre -> true drop cell
(inside the house), seconds with the trunk within 1.0 / 0.5 / 0.25 / 0.15 m of it (all goals, and inside follow goals),
min distance inside follow goals and outside them, approaches < 0.15 m (time list), and the fall flag (log FALLEN).
With --tsv prints one tab-separated line per run."""
import sys, json, os
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
DIST = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
def dd(x, y):
    jj, ii = int((y - y0) / r), int((x - x0) / r)
    if not (0 <= jj < DIST.shape[0] and 0 <= ii < DIST.shape[1]): return 9.0
    return float(DIST[jj, ii])
tsv = "--tsv" in sys.argv
runs = [a for a in sys.argv[1:] if not a.startswith("--")]
if tsv: print("run\tfall\tmin_all\tmin_follow\tmin_other\ts<1.0\ts<0.5\ts<0.25\ts<0.15\tfollow_s<0.5\tfollow_s<0.25\tapproaches<0.15")
for run in runs:
    th = [1.0, 0.5, 0.25, 0.15]; acc = [0.0] * 4; accf = [0.0] * 4
    mn = mnf = mno = 9.0; prev = None; app = []; inside = False
    for l in open(run):
        try: q = json.loads(l)
        except Exception: continue
        if not q.get("truth") or q.get("sim_t") is None: continue
        t = q.get("sim_t"); d = dd(*q["truth"][:2])
        kind = (q.get("nav") or {}).get("kind")
        fol = kind == "follow"
        mn = min(mn, d)
        if fol: mnf = min(mnf, d)
        else: mno = min(mno, d)
        if prev is not None:
            dt = min(t - prev, 0.5)
            for k, v in enumerate(th):
                if d < v:
                    acc[k] += dt
                    if fol: accf[k] += dt
        if d < 0.15 and not inside: app.append(round(t, 1)); inside = True
        if d > 0.2: inside = False
        prev = t
    log = os.path.join(os.path.dirname(run), "log_" + os.path.basename(run).replace(".jsonl", ".txt"))
    fell = int("FALLEN" in open(log).read()) if os.path.exists(log) else -1
    name = os.path.basename(run)[:-6]
    if tsv:
        print(f"{name}\t{fell}\t{mn:.3f}\t{mnf:.3f}\t{mno:.3f}\t" + "\t".join(f"{a:.1f}" for a in acc) + f"\t{accf[1]:.1f}\t{accf[2]:.1f}\t{app}")
    else:
        print(f"{name:22s} fall {fell} min {mn:.3f} (follow {mnf:.3f}, other {mno:.3f}) s within 1.0/0.5/0.25/0.15 m: " + "/".join(f"{a:.0f}" for a in acc) + f" (in follow {accf[1]:.0f} s <0.5, {accf[2]:.0f} s <0.25) approaches<0.15 at {app}")
