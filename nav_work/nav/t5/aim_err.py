"""t5/aim_err.py RUN.jsonl ...: while the target is seen (follow obs) in follow goals: |aim - (odometry yaw + measured
head yaw)| median / p90 (rad), and |true bearing - measured head yaw| (how far the camera centre is off the target)."""
import sys, json, math
import numpy as np
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
for r in sys.argv[1:]:
    e1, e2 = [], []
    for l in open(r):
        f = json.loads(l); fo = f.get("follow") or {}
        if fo.get("kind") != "follow" or not fo.get("obs") or not fo.get("head") or fo.get("aim") is None: continue
        hj = fo["head"]["j"]; e1.append(abs(w(fo["aim"] - (f["odom"][2] + hj)))); e2.append(abs(w(fo["brg_t"] - hj)))
    print(r.split("/")[-1], "n", len(e1), "aim-camera med/p90 %.3f/%.3f" % (np.median(e1), np.percentile(e1, 90)), "target-camera med/p90 %.3f/%.3f" % (np.median(e2), np.percentile(e2, 90)))
