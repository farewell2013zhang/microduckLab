"""t5b/avoid.py RUN.jsonl [...] : design 055 T5b task 1 - how much of the "blocked" follow time was avoidable.

Per out-of-view episode inside follow goals (truth in_view false), classified by its first 1 s:
  "block" = the target was behind a truth view blocker at the onset (>= 50 % of the first 1 s blocked), else "other"
  (beyond reach / aim wrong; blocked time later in such an episode is a search failure, not an occlusion).
For each block episode at onset t0:
  - prediction lead: the largest L in 0.25..3 s such that at t0 - L the estimate was seen (unseen < 0.5 s) and its
    mode + vel x L (stopped at a truth wall) was behind a truth blocker from the robot's position at t0 - L
    ("the estimate predicted the hiding L s ahead"); also lead with the controller rule (dec.reason occl / vp set
    in [t0-3, t0]) and what the robot did in the 3 s before (acts)
  - reachable spot (truth, oracle on the target path): time-expanded reachability on a 5 cm grid of truth free floor
    with >= 0.15 m clearance: start at the robot's position at t0 - lead, grow by v per step (geodesic), from t0 on
    keep only cells that see the truth target (view blockers, <= 20 m, >= 0.45 m) at that time, up to t0 + H.
    Avoidable(v, lead, H) = a set survives. lead = the prediction lead (Lp) or a fixed 0 / 1.5 / 3 s; H = 3 s or the
    episode's own hidden time capped at 10 s.
Reported: blocked time share inside avoidable block episodes, of all blocked follow-goal time.
"""
import sys, json, math
import numpy as np
import cv2

D53 = "/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz"
T = np.load(D53)
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
G = 0.05
f = int(round(G / tres))
occ5 = occ[: occ.shape[0] // f * f, : occ.shape[1] // f * f].reshape(occ.shape[0] // f, f, occ.shape[1] // f, f).any(axis=(1, 3))
dist5 = cv2.distanceTransform((~occ5).astype(np.uint8), cv2.DIST_L2, 5) * G
FREE = dist5 >= 0.15
H5, W5 = FREE.shape
b = open("/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin", "rb").read(); nl = b.index(b"\n")
hd = json.loads(b[:nl]); VB = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd["h"], hd["w"]).astype(bool)
cx = tx0 + (np.arange(W5) + 0.5) * G
cy = ty0 + (np.arange(H5) + 0.5) * G


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def rel(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]; c, s = math.cos(p[2]), math.sin(p[2])
    return [c * dx + s * dy, -s * dx + c * dy, wrap(q[2] - p[2])]
def comp(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return [p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap(p[2] + d[2])]


def blocked(a, q):
    n = int(max(abs(q[0] - a[0]), abs(q[1] - a[1])) / (hd["res"] * 0.5)) + 1
    for k in range(1, n):
        g = k / n; i = int((a[0] + g * (q[0] - a[0]) - hd["x0"]) / hd["res"]); j = int((a[1] + g * (q[1] - a[1]) - hd["y0"]) / hd["res"])
        if 0 <= i < hd["w"] and 0 <= j < hd["h"] and VB[j, i]: return True
    return False


def vis_cells(js, is_, q):
    """bool per cell (js, is_ index arrays): target point q visible (view blockers, 0.45..20 m)"""
    if len(js) == 0: return np.zeros(0, bool)
    px, py = cx[is_], cy[js]
    d = np.hypot(q[0] - px, q[1] - py)
    ok = (d >= 0.45) & (d <= 20.0)
    K = int(d.max() / (hd["res"] * 0.5)) + 2
    g = (np.arange(1, K) / K)[None, :]
    sx = px[:, None] + g * (q[0] - px)[:, None]; sy = py[:, None] + g * (q[1] - py)[:, None]
    ii = ((sx - hd["x0"]) / hd["res"]).astype(int); jj = ((sy - hd["y0"]) / hd["res"]).astype(int)
    inb = (ii >= 0) & (jj >= 0) & (ii < hd["w"]) & (jj < hd["h"])
    hit = np.zeros_like(inb)
    hit[inb] = VB[jj[inb], ii[inb]]
    return ok & ~hit.any(axis=1)


DISK = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def reach(p0, t_start, t0, t_end, v, tgt):
    """time-expanded reachability; tgt(t) -> truth target point. True if some cell set survives to t_end"""
    i0, j0 = int((p0[0] - tx0) / G), int((p0[1] - ty0) / G)
    S = np.zeros_like(FREE)
    if not (0 <= i0 < W5 and 0 <= j0 < H5): return False
    # start: the robot's own cell (free or not) and free neighbours
    S[j0, i0] = True
    dt = G / v
    t = t_start
    while t < t_end - 1e-9:
        S = cv2.dilate(S.astype(np.uint8), DISK).astype(bool) & FREE
        S[j0, i0] |= t == t_start
        t += dt
        if t >= t0:
            js, is_ = np.nonzero(S)
            q = tgt(min(t, t_end))
            keep = vis_cells(js, is_, q)
            S2 = np.zeros_like(S); S2[js[keep], is_[keep]] = True; S = S2
            if not S.any(): return False
    return True


def analyse(run):
    R = [json.loads(l) for l in open(run)]
    R = [r for r in R if r.get("follow")]
    acq = [k for k, r in enumerate(R) if r["follow"].get("on")]
    if not acq: return None
    W = [r for r in R[acq[0]:] if r["follow"].get("kind") not in ("home",)]
    t = np.array([r["sim_t"] for r in W]); dt = np.diff(t, append=t[-1])
    iv = np.array([bool(r["follow"]["in_view"]) for r in W])
    fol = np.array([r["follow"].get("kind") == "follow" for r in W])
    mv = [r["follow"].get("mover_w") for r in W]
    blk = np.array([bool(m) and (r["follow"]["dist_t"] > 20 or blocked(r["truth"][:2], m)) and not iv[k] for k, (r, m) in enumerate(zip(W, mv))])
    tot_fol = (dt * fol).sum(); tot_blk = (dt * (fol & blk)).sum()
    tmv = np.array([r["sim_t"] for r, m in zip(W, mv) if m]); pmv = np.array([m for m in mv if m])
    tgt = lambda tt: (float(np.interp(tt, tmv, pmv[:, 0])), float(np.interp(tt, tmv, pmv[:, 1])))
    eps = []
    k = 1
    while k < len(W):
        if fol[k] and not iv[k] and iv[k - 1]:
            j = k
            while j < len(W) and not iv[j] and fol[j]: j += 1
            eps.append((k, j)); k = j
        else:
            k += 1
    out = []
    for k, j in eps:
        t0 = t[k]; D = t[min(j, len(W) - 1)] - t0
        first = (t >= t0) & (t < t0 + 1.0) & (np.arange(len(W)) < j)
        bshare = (dt * (first & blk)).sum() / max((dt * first).sum(), 1e-9)
        bt = (dt[k:j] * blk[k:j]).sum()
        typ = "block" if bshare >= 0.5 else "other"
        e = dict(t0=round(W[k]["t"], 1), D=round(D, 1), blk_t=bt, typ=typ, closed=j < len(W))
        if typ == "block":
            # prediction lead from the estimate
            Lp = 0.0
            for L in np.arange(0.25, 3.01, 0.25):
                kk = np.searchsorted(t, t0 - L)
                if kk >= k or kk < 0: continue
                r = W[kk]; fo = r["follow"]; es = fo.get("est")
                if not es or fo.get("unseen", 99) > 0.5: continue
                od, tr = r["odom"], r["truth"]
                pw = comp(tr, rel(od, [es["mode"][0], es["mode"][1], 0.0]))
                ang = tr[2] - od[2]; vx, vy = es["vel"]; vw = (math.cos(ang) * vx - math.sin(ang) * vy, math.sin(ang) * vx + math.cos(ang) * vy)
                # step along the velocity, stop at a truth wall
                p = [pw[0], pw[1]]
                for s in np.arange(0.05, L + 1e-9, 0.05):
                    qx, qy = pw[0] + vw[0] * s, pw[1] + vw[1] * s
                    ii, jj = int((qx - tx0) / tres), int((qy - ty0) / tres)
                    if not (0 <= ii < occ.shape[1] and 0 <= jj < occ.shape[0]) or occ[jj, ii]: break
                    p = [qx, qy]
                if blocked(tr[:2], p): Lp = max(Lp, float(L))
            e["Lp"] = Lp
            # controller: occl decision / viewpoint in [t0-3, t0]; acts
            pre = [W[x] for x in range(len(W)) if t0 - 3 <= t[x] < t0]
            occl = [t0 - x["sim_t"] for x in pre if (x["follow"].get("dec") or {}).get("reason") == "occl"]
            e["occl_lead"] = max(occl) if occl else 0.0
            e["vp_pre"] = any(x["follow"].get("vp_h") for x in pre)
            acts = {}
            for x in pre: acts[x["follow"].get("act")] = acts.get(x["follow"].get("act"), 0) + 1
            e["acts"] = acts
            e["walked_pre"] = sum(math.hypot(b["truth"][0] - a["truth"][0], b["truth"][1] - a["truth"][1]) for a, b in zip(pre[:-1], pre[1:]))
            e["spd"] = float(np.median([x["follow"].get("spd_t") or 0 for x in W[max(0, k - 10):k + 1]]))
            e["dist"] = W[k]["follow"]["dist_t"]
            for v in (0.09, 0.15, 0.2):
                for lead_name in ("Lp", "0", "1.5", "3"):
                    lead = Lp if lead_name == "Lp" else float(lead_name)
                    ks = np.searchsorted(t, t0 - lead); ks = min(max(ks, 0), k)
                    p0 = W[ks]["truth"][:2]
                    for hn, hh in (("3", min(3.0, D)), ("D", min(D, 10.0))):
                        e[f"av_{v}_{lead_name}_{hn}"] = reach(p0, t[ks], t0, t0 + max(hh, 0.1), v, tgt)
        out.append(e)
    return dict(run=run, tot_fol=tot_fol, tot_blk=tot_blk, eps=out)


if __name__ == "__main__":
    res = []
    for r in sys.argv[1:]:
        a = analyse(r)
        if a is None: continue
        res.append(a)
        bl = [e for e in a["eps"] if e["typ"] == "block"]
        tb = sum(e["blk_t"] for e in bl)
        print(f"== {r.split('/')[-1]}: follow {a['tot_fol']:.0f} s, blocked {a['tot_blk']:.0f} s ({a['tot_blk'] / a['tot_fol']:.1%}); block episodes {len(bl)} hold {tb:.0f} s of it, other episodes {sum(e['blk_t'] for e in a['eps'] if e['typ'] != 'block'):.0f} s")
        for e in bl:
            if e["D"] >= 2:
                print(f"   t={e['t0']} D={e['D']} blk={e['blk_t']:.1f} spd={e['spd']:.2f} dist={e['dist']:.2f} Lp={e['Lp']} occl_lead={e['occl_lead']:.1f} vp_pre={e['vp_pre']} walked3s={e['walked_pre']:.2f} "
                      f"av(0.15,Lp,3/D)={e['av_0.15_Lp_3']}/{e['av_0.15_Lp_D']} av(0.15,3,D)={e['av_0.15_3_D']} acts={e['acts']}")
    json.dump(res, open(sys.argv[0].replace("avoid.py", "avoid.json"), "w"), default=str)
    # summary
    tb_all = sum(a["tot_blk"] for a in res); tf = sum(a["tot_fol"] for a in res)
    E = [e for a in res for e in a["eps"] if e["typ"] == "block"]
    tbe = sum(e["blk_t"] for e in E)
    print(f"\nALL: follow {tf:.0f} s, blocked {tb_all:.0f} s ({tb_all / tf:.1%}); in block-onset episodes {tbe:.0f} s ({tbe / tb_all:.1%} of blocked); n block episodes {len(E)}")
    L = np.array([e["Lp"] for e in E]); wts = np.array([e["blk_t"] for e in E])
    print(f"prediction lead from the estimate: none {np.mean(L == 0):.0%} of episodes ({wts[L == 0].sum() / tbe:.0%} of their blocked time), >=1 s {np.mean(L >= 1):.0%} ({wts[L >= 1].sum() / tbe:.0%}), >=2 s {np.mean(L >= 2):.0%}; median {np.median(L):.2f}")
    oc = np.array([e["occl_lead"] for e in E]); vp = np.array([e["vp_pre"] for e in E])
    print(f"controller: occl decision in the 3 s before {np.mean(oc > 0):.0%}, viewpoint set {np.mean(vp):.0%}; median walked in the 3 s before {np.median([e['walked_pre'] for e in E]):.2f} m")
    for v in (0.09, 0.15, 0.2):
        for ln in ("Lp", "0", "1.5", "3"):
            s3 = sum(e["blk_t"] for e in E if e[f"av_{v}_{ln}_3"]); sD = sum(e["blk_t"] for e in E if e[f"av_{v}_{ln}_D"])
            n3 = sum(1 for e in E if e[f"av_{v}_{ln}_3"]); nD = sum(1 for e in E if e[f"av_{v}_{ln}_D"])
            print(f"v {v} lead {ln:>3}: avoidable (target kept 3 s) {n3}/{len(E)} eps = {s3 / tb_all:.1%} of blocked; (kept the whole hidden time <= 10 s) {nD} eps = {sD / tb_all:.1%} of blocked = {sD / tf:.1%} of follow time")
