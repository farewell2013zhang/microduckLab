"""check/commonspot.py: one spot for ALL runs (not chosen per run with hindsight): LOS share (A) and the realistic
camera (D: lock / lose rules, hold-last or sweep, slew 2.3 rad/s, 13.1 deg half view) at a few corridor spots."""
import sys, json, math, numpy as np
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b/check"); import fovcheck as F
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b"); import avoid as A
SP = [(-0.57, -1.72), (-0.97, -1.67), (0.12, -1.72), (-0.27, -2.02)]
res = {s: [] for s in SP}
for s in range(8, 14):
    for mv in "lu":
        R = []
        for l in open(f"t5/runs/t5d_{mv}_s{s}.jsonl"):
            try: r = json.loads(l)
            except Exception: continue
            if r.get("follow"): R.append(r)
        k0 = next(i for i, r in enumerate(R) if r["follow"].get("on"))
        W = [r for r in R[k0:] if r["follow"].get("kind") != "home"]
        t = np.array([r["sim_t"] for r in W]); fol = np.array([r["follow"].get("kind") == "follow" for r in W])
        mk = [i for i, r in enumerate(W) if r["follow"].get("mover_w")]; tm = t[mk]; pm = np.array([W[i]["follow"]["mover_w"] for i in mk])
        ts = np.arange(t[0], t[-1], 0.1); folI = np.interp(ts, t, fol.astype(float)) > 0.5
        Q = np.c_[np.interp(ts, tm, pm[:, 0]), np.interp(ts, tm, pm[:, 1])]; Tf = folI.sum() * 0.1
        for sp in SP:
            d = np.hypot(Q[:, 0] - sp[0], Q[:, 1] - sp[1])
            los = np.array([(0.45 <= dd <= 20) and not A.blocked(sp, q) for dd, q in zip(d, Q)])
            brg = np.arctan2(Q[:, 1] - sp[1], Q[:, 0] - sp[0])
            a = (los & folI).sum() * 0.1 / Tf
            dd = max(F.sim_fixed(los, brg, folI, 0.1, m) for m in ("D1", "D2")) / Tf
            res[sp].append((a, dd))
for sp, L in res.items():
    L = np.array(L); print(f"spot {sp}: LOS {L[:,0].mean():.1%} (min {L[:,0].min():.1%}), realistic camera {L[:,1].mean():.1%} (min {L[:,1].min():.1%})")
