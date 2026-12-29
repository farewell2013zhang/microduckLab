"""per run: odom heading error vs truth, SLAM pose_h heading error (house frame via .h2w), yaw_k timeline,
tilt_est, mode shares, walked per sim time."""
import json, math, sys, collections
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
for run in sys.argv[1:]:
    h2w = [float(x) for x in open(G + run + ".h2w").read().split(",")]
    off = None; eo = []; es = []; ks = []; te = []; modes = collections.Counter(); T = []
    kfirst = None; kchg = 0; kprev = 0.0; walked = 0; prevtr = None; t0 = None
    for l in open(G + run + ".jsonl"):
        if '"d_odom"' not in l: continue
        r = json.loads(l); t = r["sim_t"]
        if t0 is None: t0 = t
        tr = r["truth"]; od = r["odom"]
        if off is None: off = wrap(od[2] - tr[2])
        eo.append((t, math.degrees(wrap(od[2] - tr[2] - off))))
        ph = (r.get("nav") or {}).get("pose_h")
        if ph: es.append((t, math.degrees(wrap(ph[2] - (tr[2] - h2w[2])))))
        k = r.get("yaw_k")
        if k is not None:
            if k != kprev:
                kchg += 1
                if kfirst is None: kfirst = (t, k)
                kprev = k
            ks.append((t, k))
        if "tilt_est" in r: te.append(r["tilt_est"])
        modes[r["mode"].split(" {")[0]] += 1
        if prevtr: walked += math.hypot(tr[0] - prevtr[0], tr[1] - prevtr[1])
        prevtr = tr; T.append(t)
    n = sum(modes.values())
    def stats(e, lo=None, hi=None):
        v = [abs(x) for t, x in e if (lo is None or t - t0 >= lo) and (hi is None or t - t0 < hi)]
        if not v: return "-"
        v.sort(); return f"med {v[len(v)//2]:.1f} p90 {v[int(.9*len(v))]:.1f} max {v[-1]:.1f}"
    kv = sorted(set(round(k, 4) for _, k in ks))
    kend = ks[-1][1] if ks else None
    print(f"## {run}: {T[-1]-t0:.0f} s, walked {walked:.1f} m ({walked/(T[-1]-t0)*60:.1f} m/min)")
    print(f"  odom hdg err  all {stats(eo)} | first300 {stats(eo,0,300)}")
    import statistics
    o = statistics.median(x for t, x in es if t - t0 < 60) if es else 0
    es = [(t, math.degrees(wrap(math.radians(x - o)))) for t, x in es]
    print(f"  slam hdg err (minus first-60s median {o:.1f}) all {stats(es)} | first300 {stats(es,0,300)}")
    if ks: print(f"  yaw_k first {kfirst and (round(kfirst[0]-t0,1), round(kfirst[1],4))} changes {kchg} end {kend:.4f} range [{min(k for _,k in ks):.4f},{max(k for _,k in ks):.4f}]")
    if te:
        import statistics
        print(f"  tilt_est deg pitch med {math.degrees(statistics.median(x[0] for x in te)):+.2f} end {math.degrees(te[-1][0]):+.2f}; roll med {math.degrees(statistics.median(x[1] for x in te)):+.2f}")
    print("  modes " + ", ".join(f"{m} {c/n*100:.0f}%" for m, c in modes.most_common(8)))
