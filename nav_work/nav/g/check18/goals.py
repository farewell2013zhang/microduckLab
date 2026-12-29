import json, sys, collections
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
for run in sys.argv[1:]:
    d = collections.defaultdict(float); c = collections.Counter(); tot = 0
    rows = []
    for l in open(G + run + ".explore.jsonl"):
        r = json.loads(l)
        if "result" in r:
            d[(r["kind"], r["result"])] += r.get("s", 0); c[(r["kind"], r["result"])] += 1; tot += r.get("s", 0)
            rows.append((r["kind"], r["result"], round(r.get("s", 0), 1), round(r.get("travel", 0), 2)))
    print("##", run, f"total {tot:.0f} s")
    for k, v in sorted(d.items(), key=lambda x: -x[1]): print(f"   {k}: n {c[k]} {v:.0f} s")
    if len(sys.argv) == 2: print(rows)
