import json, sys, collections
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
print(f"{'run':10s} {'tot':>5s} {'lr_s':>5s} {'nol_s':>5s} {'loop':>4s} {'nol':>4s} {'lr':>3s} share")
for run in sys.argv[1:]:
    try: L = [json.loads(l) for l in open(G + run + "L3.explore.jsonl")]
    except Exception: print(run, "missing"); continue
    R = [r for r in L if "result" in r]
    tot = sum(r.get("s", 0) for r in R)
    lr = sum(r.get("s", 0) for r in R if r["result"] == "loop_return")
    nl = sum(r.get("s", 0) for r in R if r["result"] == "noloop")
    print(f"{run:10s} {tot:5.0f} {lr:5.0f} {nl:5.0f} {sum(1 for r in R if r['result']=='loop'):4d} {sum(1 for r in R if r['result']=='noloop'):4d} {sum(1 for r in R if r['result']=='loop_return'):3d} {(lr+nl)/tot*100:4.0f}%")
