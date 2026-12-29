"""heading error (d_odom = SLAM input, vs truth) over node 1 (start spin node): spread = smear of the start submap"""
import json, math, sys
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
for run in sys.argv[1:]:
    t0 = None; e = []; off = None; n2 = None; kt = None
    for l in open(G + run + "L3.jsonl"):
        if '"d_odom"' not in l: continue
        r = json.loads(l); t = r["sim_t"]; t0 = t0 or t
        n = (r.get("nav") or {}).get("nodes")
        if n is not None and n >= 3: n2 = t - t0; break
        if kt is None and r.get("yaw_k"): kt = t - t0
        x = w(r["d_odom"][2] - r["truth"][2])
        if off is None: off = x
        e.append(math.degrees(w(x - off)))
    e2 = sorted(e)
    print(f"{run:8s} node1 0-{n2:.1f}s  k at {kt}  err min {e2[0]:+.1f} max {e2[-1]:+.1f} spread {e2[-1]-e2[0]:.1f}  p10-p90 {e2[int(.1*len(e2))]:+.1f}..{e2[int(.9*len(e2))]:+.1f}")
