"""t3/check/analyse.py RUN.jsonl ...: independent review numbers for T3 follow runs.
- act shares inside follow goals, in-view by act, truth body motion by act (yaw rate, speed)
- aim error: |truth bearing| when an observation came in; turn-sign agreement with truth bearing
- am pairing check: compose(am, odom_prev) vs pose_h, and compose(am, odom_now) vs pose_h
- decision reasons and viewpoint choices
- ToF hit points logged for SLAM (post filter) within 0.35 m of the mover (truth) = leaks into SLAM
"""
import sys, json, math
from collections import Counter
import numpy as np


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def comp(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return [p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap(p[2] + d[2])]


for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if l.startswith('{"')]
    R = [f for f in R if "sim_t" in f]
    print("==", run.split("/")[-1], len(R), "frames")
    F = [(i, f) for i, f in enumerate(R) if f.get("follow") and f["follow"].get("kind") == "follow" and f["follow"].get("act")]
    n = len(F)
    acts = Counter(f["follow"].get("act") for _, f in F)
    print(f"  follow-goal frames {n}: " + ", ".join(f"{k} {v / n:.0%}" for k, v in acts.most_common()))
    # in view inside follow vs outside (after first acquisition)
    k0 = next((i for i, f in enumerate(R) if f.get("follow") and f["follow"].get("on")), None)
    if k0 is None:
        continue
    W = R[k0:]
    kinds = Counter(f["follow"].get("kind") for f in W if f.get("follow"))
    ivk = {}
    for f in W:
        fo = f.get("follow")
        if not fo: continue
        ivk.setdefault(fo.get("kind"), []).append(fo["in_view"])
    print("  in view by goal kind: " + ", ".join(f"{k} {np.mean(v):.1%} (n {len(v)})" for k, v in ivk.items()))
    # by act inside follow, truth motion
    by = {}
    for (i, f) in F:
        if i + 1 >= len(R): continue
        g = R[i + 1]; dt = g["sim_t"] - f["sim_t"]
        if dt <= 0: continue
        yr = wrap(g["truth"][2] - f["truth"][2]) / dt
        sp = math.hypot(g["truth"][0] - f["truth"][0], g["truth"][1] - f["truth"][1]) / dt
        by.setdefault(f["follow"]["act"], []).append((f["follow"]["in_view"], abs(yr), sp, f.get("vx", 0), f.get("vyaw", 0)))
    for a, v in by.items():
        v = np.array(v, float)
        print(f"   {a:11s} n {len(v):5d} in view {v[:, 0].mean():.1%}  |yaw rate| med {np.median(v[:, 1]):.2f} rad/s  speed med {np.median(v[:, 2]):.3f} m/s  cmd vx>0.01 {np.mean(v[:, 3] > 0.01):.0%} cmd |vyaw| med {np.median(np.abs(v[:, 4])):.2f}")
    # aim error when an observation came in (truth bearing in body frame)
    seen = [f["follow"] for _, f in F if f["follow"].get("obs") and not f["follow"]["obs"]["wrong"]]
    if seen:
        b = np.degrees(np.abs([s["brg_t"] for s in seen]))
        print(f"  aim error when seen (|truth bearing|) n {len(b)} median {np.median(b):.1f} p90 {np.percentile(b, 90):.1f} deg (half view 13.1)")
    # turn sign vs truth bearing (only where target within 6 m)
    tv = [(f["follow"]["act"], f["follow"]["brg_t"], f["follow"].get("unseen", -1), f["follow"]["in_view"]) for _, f in F if f["follow"]["act"].startswith("Turn") and f["follow"]["dist_t"] > 0]
    for lab, sel in (("seen<0.5s", lambda u, iv: 0 <= u < 0.5), ("unseen>=0.5s", lambda u, iv: u >= 0.5)):
        x = [(1.0 if a == "Turn(1.0)" else -1.0) * b for a, b, u, iv in tv if sel(u, iv)]
        if x:
            x = np.array(x)
            print(f"  turn toward truth ({lab}): n {len(x)}  sign right {np.mean(x > 0):.0%}")
    # am pairing: pose_h(frame k) vs am(k) o odom(k-1) and am(k) o odom(k)
    e_prev, e_now = [], []
    for k in range(1, len(R)):
        f = R[k]; fo = f.get("follow"); nv = f.get("nav")
        if not fo or not fo.get("am") or not nv or not nv.get("pose_h"): continue
        am = fo["am"]; ph = nv["pose_h"]
        a = comp(am, R[k - 1]["odom"]); b = comp(am, f["odom"])
        e_prev.append(math.hypot(a[0] - ph[0], a[1] - ph[1])); e_now.append(math.hypot(b[0] - ph[0], b[1] - ph[1]))
    if e_prev:
        print(f"  am o odom(k-1) vs pose_h: median {np.median(e_prev) * 1000:.2f} mm, p99 {np.percentile(e_prev, 99) * 1000:.1f} mm;  am o odom(k): median {np.median(e_now) * 1000:.2f} mm p99 {np.percentile(e_now, 99) * 1000:.1f} mm")
    # decisions
    dec = [f["follow"]["dec"] for _, f in F if f["follow"].get("dec")]
    rc = Counter(d["reason"] for d in dec)
    ch = [d for d in dec if d.get("choose")]
    best_ok = sum(1 for d in ch if d["choose"]["best"] and d["choose"]["best"]["vis"] > 0.1)
    print(f"  decisions {len(dec)}: reasons " + ", ".join(f"{k or 'none'} {v}" for k, v in rc.most_common()) + f"; choose ran {len(ch)}, best vis>0.1 {best_ok}")
    if ch:
        st = np.array([d["choose"]["stay"] for d in ch]); bs = np.array([d["choose"]["best"]["score"] if d["choose"]["best"] else 0 for d in ch])
        bl = np.array([d["choose"]["best"]["len"] if d["choose"]["best"] else np.nan for d in ch])
        print(f"   stay score median {np.median(st):.2f}, best score median {np.median(bs):.2f}, best > 1.3 stay {np.mean(bs > 1.3 * st):.0%}, best route len median {np.nanmedian(bl):.2f} m")
        for rs in rc:
            sub = [d for d in ch if d["reason"] == rs]
            if sub:
                print(f"   {rs:12s} n {len(sub)} best>1.3 stay {np.mean([ (d['choose']['best']['score'] if d['choose']['best'] else 0) > 1.3 * d['choose']['stay'] for d in sub]):.0%} speed>0.5 {np.mean([d['speed'] > 0.5 for d in sub]):.0%}")
    # mover truth speed distribution inside follow
    sp = np.array([f["follow"]["spd_t"] for _, f in F])
    print(f"  mover truth speed in follow frames: moving(>0.1) {np.mean(sp > 0.1):.0%}, median while moving {np.median(sp[sp > 0.1]) if (sp > 0.1).any() else 0:.2f} m/s")
    # in-view breakdown: why not in view (truth): outside half view / blocked / no mover
    oc = Counter()
    for _, f in F:
        fo = f["follow"]
        if fo["in_view"]: oc["in"] += 1
        elif abs(fo["brg_t"]) > math.radians(13.1): oc["out_of_fov"] += 1
        else: oc["blocked"] += 1
    print("  follow frames truth view: " + ", ".join(f"{k} {v / n:.0%}" for k, v in oc.items()))
    # ToF leak: logged SLAM hits (post filter) near the mover
    leak = 0; leak_f = 0; near_f = 0; filt_f = 0
    for f in W:
        fo = f.get("follow"); tz = f.get("tofz")
        if not fo or not tz or not fo.get("mover_w"): continue
        m = fo["mover_w"]; tr = f["truth"]
        if math.hypot(m[0] - tr[0], m[1] - tr[1]) > 2.5: continue
        hits = [comp(tr, [p[0], p[1], 0])[:2] for p in tz.get("zh", [])]
        c = sum(1 for h in hits if abs(h[0] - m[0]) < 0.28 and abs(h[1] - m[1]) < 0.18 + 0.1)  # rough box 0.45x0.2 + margin
        c = sum(1 for h in hits if math.hypot(h[0] - m[0], h[1] - m[1]) < 0.3)
        if c:
            leak += c; leak_f += 1
        if fo.get("filt", 0) > 0: filt_f += 1
        near_f += 1
    print(f"  ToF: frames mover < 2.5 m {near_f}; frames with post-filter SLAM hits within 0.3 m of mover {leak_f} ({leak} points); frames with filtering {filt_f}")
