"""check/avoid_dp.py RUN.jsonl [...]: review of t5b/avoid.py. Same episodes (follow goals, truth in_view false after
true; 'block' = >= 50 % of the first 1 s behind a truth view blocker or > 20 m), but instead of the all-or-nothing
test (a cell set that sees the target for the WHOLE horizon) a DP gives the most hidden-episode seconds that could
have been in sight (LOS, oracle aim, like avoid.py) by a robot at V m/s starting at t0 - lead, over [t0, t0 + min(D, 10)],
4- (cross, as avoid.py) or 8-connected moves. Reports recoverable seconds as a share of all blocked follow time."""
import sys, json, math
import numpy as np, cv2
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b/check")
import fovcheck as F
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b")
import avoid as A

RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def dp(p0, ts0, t0, t1, v, tgt, kern):
    dt = F.G / v
    ts = np.arange(ts0, t1, dt)
    NEG = np.float32(-1e9)
    V = np.zeros((F.H5, F.W5), np.float32); V[~F.FREE] = NEG
    for k in range(len(ts) - 1, -1, -1):
        Vn = cv2.dilate(V, kern)
        if ts[k] >= t0:
            ok, _ = F.vis_map(tgt(ts[k]))
            m = np.zeros((F.H5, F.W5), np.float32); m[F.JS[ok], F.IS[ok]] = dt
            Vn = Vn + m
        Vn[~F.FREE] = NEG
        V = Vn
    i0, j0 = int((p0[0] - F.tx0) / F.G), int((p0[1] - F.ty0) / F.G)
    sl = (slice(max(j0 - 1, 0), j0 + 2), slice(max(i0 - 1, 0), i0 + 2))
    return max(float(V[sl].max()), 0.0)


def main(paths, v=0.15):
    tot_blk = 0.0; rec = {}; nb = 0; tbe = 0.0; tot_fol = 0.0
    for path in paths:
        R = [json.loads(l) for l in open(path)]
        R = [r for r in R if r.get("follow")]
        acq = [k for k, r in enumerate(R) if r["follow"].get("on")]
        W = [r for r in R[acq[0]:] if r["follow"].get("kind") not in ("home",)]
        t = np.array([r["sim_t"] for r in W]); dtt = np.diff(t, append=t[-1])
        iv = np.array([bool(r["follow"]["in_view"]) for r in W])
        fol = np.array([r["follow"].get("kind") == "follow" for r in W])
        mv = [r["follow"].get("mover_w") for r in W]
        blk = np.array([bool(m) and (r["follow"]["dist_t"] > 20 or A.blocked(r["truth"][:2], m)) and not iv[k] for k, (r, m) in enumerate(zip(W, mv))])
        tot_blk += (dtt * (fol & blk)).sum(); tot_fol += (dtt * fol).sum()
        tmv = np.array([r["sim_t"] for r, m in zip(W, mv) if m]); pmv = np.array([m for m in mv if m])
        tgt = lambda tt: (float(np.interp(tt, tmv, pmv[:, 0])), float(np.interp(tt, tmv, pmv[:, 1])))
        k = 1
        while k < len(W):
            if fol[k] and not iv[k] and iv[k - 1]:
                j = k
                while j < len(W) and not iv[j] and fol[j]: j += 1
                t0 = t[k]; D = t[min(j, len(W) - 1)] - t0
                first = (t >= t0) & (t < t0 + 1.0) & (np.arange(len(W)) < j)
                bshare = (dtt * (first & blk)).sum() / max((dtt * first).sum(), 1e-9)
                if bshare >= 0.5 and D > 0.3:
                    bt = (dtt[k:j] * blk[k:j]).sum(); nb += 1; tbe += bt
                    H = min(D, 10.0)
                    for lead in (0.0, 1.5, 3.0):
                        ks = min(max(np.searchsorted(t, t0 - lead), 0), k)
                        for kn, kern in (("4", F.KERN), ("8", RECT)):
                            got = dp(W[ks]["truth"][:2], t[ks], t0, t0 + H, v, tgt, kern)
                            # credit at most the blocked seconds inside the horizon
                            cap = (dtt[k:j] * blk[k:j] * (t[k:j] < t0 + H)).sum()
                            rec[(lead, kn)] = rec.get((lead, kn), 0.0) + min(got, cap)
                k = j
            else:
                k += 1
        print(path.split("/")[-1], "done", flush=True)
    print(f"follow {tot_fol:.0f} s, blocked {tot_blk:.0f} s, block episodes {nb} hold {tbe:.0f} s")
    for (lead, kn), s in sorted(rec.items()):
        print(f"v {v} lead {lead} moves {kn}-conn: recoverable {s:.0f} s = {s / tot_blk:.1%} of blocked, {s / tbe:.1%} of block-episode blocked time, {s / tot_fol:.1%} of follow time")


if __name__ == "__main__":
    main(sys.argv[1:])
