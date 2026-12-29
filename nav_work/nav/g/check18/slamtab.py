import json, sys, statistics as st, math
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
print(f"{'run':9s} {'nodes':>5s} {'match':>5s} {'acc':>3s} {'best_med':>8s} {'2nd_med':>7s} {'scale':>6s} {'bias':>6s} {'mh_ok':>5s} {'mh_off_med':>9s} {'node_err_cm':>11s} {'hdg_err':>7s}")
for run in sys.argv[1:]:
    try: S = json.load(open(G + run + "L3.jsonl.slam.json"))
    except Exception as e: print(run, "missing"); continue
    M = S["matches"]; acc = sum(m["accepted"] for m in M)
    b = st.median([m["best"] for m in M]) if M else float('nan'); s2 = st.median([m["second"] for m in M]) if M else float('nan')
    mh = S.get("mh", []); ok = sum(1 for x in mh if x.get("ok"))
    offs = [abs(x["off_deg"]) for x in mh if x.get("ok")]
    # node error tied at node 0: rigid transform from node0 pose->truth
    N = [n for n in S["nodes"] if n.get("truth")]
    p0, t0 = N[0]["pose"], N[0]["truth"]; d = t0[2] - p0[2]
    errs = []; he = []
    for n in N:
        dx, dy = n["pose"][0] - p0[0], n["pose"][1] - p0[1]
        x = t0[0] + math.cos(d) * dx - math.sin(d) * dy; y = t0[1] + math.sin(d) * dx + math.cos(d) * dy
        errs.append(math.hypot(x - n["truth"][0], y - n["truth"][1]) * 100)
        he.append(abs(math.degrees((n["pose"][2] + d - n["truth"][2] + math.pi) % (2 * math.pi) - math.pi)))
    print(f"{run:9s} {len(S['nodes']):5d} {len(M):5d} {acc:3d} {b:8.3f} {s2:7.3f} {S.get('scale', float('nan')):6.3f} {S.get('bias', float('nan')):6.3f} {ok:2d}/{len(mh):2d} {st.median(offs) if offs else float('nan'):9.1f} {st.mean(errs):5.1f}/{max(errs):5.1f} {st.mean(he):3.1f}/{max(he):4.1f}")
