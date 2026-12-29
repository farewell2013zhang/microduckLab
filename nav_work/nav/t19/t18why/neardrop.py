import sys, json, numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
DIST = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.jsonl") if '"d_odom"' in l[:20000]]
    R = [d for d in R if d.get('truth') and d.get('sim_t')]
    dd = np.array([DIST[int((d['truth'][1]-y0)/r), int((d['truth'][0]-x0)/r)] for d in R]); t = np.array([d['sim_t'] for d in R])
    dt = np.diff(t, append=t[-1])
    near = dd < 0.3
    turn = np.array([abs(d['vyaw']) > 0.5 and abs(d['vx']) < 0.05 for d in R])
    srch = np.array([not (d.get('follow') or {}).get('locked', False) for d in R])
    # longest continuous stay < 0.3 m
    best = (0, 0, 0); s = None
    for i in range(len(R)):
        if near[i] and s is None: s = i
        if (not near[i] or i == len(R)-1) and s is not None:
            if t[i]-t[s] > best[0]: best = (t[i]-t[s], t[s], t[i])
            s = None
    print(f"{tag}: time <0.3 m {dt[near].sum():.0f} s, of it turning in place {dt[near&turn].sum():.0f} s, unlocked {dt[near&srch].sum():.0f} s; longest stay {best[0]:.0f} s ({best[1]:.0f}-{best[2]:.0f}); min {dd.min():.2f}; end t {t[-1]:.1f}")
