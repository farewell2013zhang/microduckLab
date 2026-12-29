"""check/costs.py: per-run log features for t5d (t5/runs) vs t5c2 / t5f (t5b/runs), window from the first acquisition
(score_follow.py style). In-view seconds that depend on a head beyond the HEADSAFE limits (walking |head j| > 1.0, turning
> 1.2), glance time and in-view seconds lost to glances, cue-aimed time, scan in non-follow goals, mover divergence."""
import json, glob, os, numpy as np
N = "/Users/samsung-pc/MicroduckLab/nav_work/nav"


def load(p):
    R = []
    for l in open(p):
        try: r = json.loads(l)
        except Exception: continue
        R.append(r)
    return R


def feats(p):
    R = load(p)
    F = [r for r in R if r.get("follow")]
    acq = [k for k, r in enumerate(F) if r["follow"].get("on")]
    W = F[acq[0]:] if acq else []
    t = np.array([r["sim_t"] for r in W]); dt = np.minimum(np.diff(t, append=t[-1]), 0.5)
    fo = [r["follow"] for r in W]
    iv = np.array([bool(f["in_view"]) for f in fo]); kind = np.array([f.get("kind") for f in fo], dtype=object)
    act = np.array([f.get("act") or "" for f in fo], dtype=object)
    hj = np.array([((f.get("head") or {}).get("j") or 0.0) for f in fo]); hc = np.array([((f.get("head") or {}).get("cmd") or 0.0) for f in fo])
    vyaw = np.array([abs(r.get("vyaw") or 0) for r in W])
    walk = np.isin(act, ["Walk", "Retreat"])
    turn = (vyaw > 0.3) | np.array([a.startswith("Turn") or a == "Spin" for a in act])
    lbl = np.array([((f.get("srch") or {}).get("lbl")) for f in fo], dtype=object)
    d = {}
    d["win"] = t[-1] - t[0] if len(t) else 0
    d["iv_s"] = (dt * iv).sum()
    d["fol_s"] = (dt * (kind == "follow")).sum()
    d["iv_walk_head>1.0"] = (dt * (iv & walk & (np.abs(hj) > 1.0))).sum()
    d["iv_turn_head>1.2"] = (dt * (iv & turn & ~walk & (np.abs(hj) > 1.2))).sum()
    d["walk_s"] = (dt * walk).sum()
    d["walk_head>0.3_s"] = (dt * walk * (np.abs(hj) > 0.3)).sum()
    d["walk_cmd_at1.0"] = (dt * (walk & (np.abs(np.abs(hc) - 1.0) < 0.02))).sum()
    ng = [((f.get("t5") or {}).get("n_glance")) for f in fo]
    d["n_glance"] = max([x for x in ng if x is not None], default=None)
    # glance frames: walking, head command 0 exactly while the head is still off-axis or just came back
    gl = walk & (hc == 0.0)
    d["glance_s"] = (dt * gl).sum() if d["n_glance"] is not None else 0.0
    # in-view time lost: frames in a glance with the target out of view whose glance started with it in view
    lost = 0.0; k = 0
    while k < len(W):
        if gl[k]:
            j = k
            while j < len(W) and gl[j]: j += 1
            if k > 0 and iv[k - 1]:
                # out of view inside the glance and up to 2 s after it until re-seen
                e = j
                while e < len(W) and not iv[e] and t[e] - t[j - 1] < 2.0: e += 1
                lost += (dt[k:e] * ~iv[k:e]).sum()
            k = j
        else:
            k += 1
    d["glance_lost_iv_s"] = lost
    d["cue_s"] = (dt * (lbl == "cue")).sum()
    d["nonfollow_s"] = (dt * (kind != "follow")).sum()
    d["nonfollow_headmove_s"] = (dt * ((kind != "follow") & (np.abs(hj) > 0.3))).sum()
    d["give_ups"] = max([f.get("n_giveup") or 0 for f in fo], default=0)
    d["mv"] = (t, np.array([f.get("mover_w") or [np.nan, np.nan] for f in fo], float))
    d["t_acq"] = t[0] if len(t) else None
    return d


if __name__ == "__main__":
    rows = []
    keys = ["win", "iv_s", "fol_s", "iv_walk_head>1.0", "iv_turn_head>1.2", "walk_s", "walk_head>0.3_s", "walk_cmd_at1.0", "n_glance", "glance_s", "glance_lost_iv_s", "cue_s", "nonfollow_s", "nonfollow_headmove_s", "give_ups"]
    print("run," + ",".join(keys) + ",mv_div_med_m,mv_div_frac>0.5m")
    acc = {}
    for s in (8, 9, 10, 11, 12, 13):
        for mv in ("l", "u"):
            base = feats(f"{N}/t5/runs/t5d_{mv}_s{s}.jsonl")
            for tag, p in (("t5d", None), ("t5c2", f"{N}/t5b/runs/t5c2_{mv}_s{s}.jsonl"), ("t5f", f"{N}/t5b/runs/t5f_{mv}_s{s}.jsonl")):
                d = base if p is None else feats(p)
                tb, pb = base["mv"]; tt, pt = d["mv"]
                lo, hi = max(tb[0], tt[0]), min(tb[-1], tt[-1]); g = np.arange(lo, hi, 0.5)
                ok_b = ~np.isnan(pb[:, 0]); ok_t = ~np.isnan(pt[:, 0])
                xb = np.c_[np.interp(g, tb[ok_b], pb[ok_b, 0]), np.interp(g, tb[ok_b], pb[ok_b, 1])]
                xt = np.c_[np.interp(g, tt[ok_t], pt[ok_t, 0]), np.interp(g, tt[ok_t], pt[ok_t, 1])]
                dv = np.hypot(*(xb - xt).T)
                vals = [d[k] for k in keys] + [float(np.median(dv)), float(np.mean(dv > 0.5))]
                acc.setdefault(tag, []).append(vals)
                print(f"{tag}_{mv}_s{s}," + ",".join("-" if v is None else f"{v:.1f}" if isinstance(v, float) else str(v) for v in vals), flush=True)
    for tag, L in acc.items():
        A = np.array([[np.nan if v is None else v for v in r] for r in L], float)
        print(f"MEAN {tag}," + ",".join(f"{v:.1f}" for v in np.nanmean(A, axis=0)))
