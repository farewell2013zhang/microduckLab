"""t6s/dstally.py RUN.jsonl ...: drop-safety label counts (frames) in follow/wait goals, median confirmed corridor,
share of frames the turn was allowed, final counters [glance, glance_stop, refuse_walk_unconf, refuse_walk_drop,
refuse_turn, walkout, vp_dropped]."""
import sys, json, collections, statistics
for f in sys.argv[1:]:
    c = collections.Counter(); cl = []; tk = 0; n = 0; last = None
    for l in open(f):
        if '"ds"' not in l: continue
        try: d = json.loads(l)["ds"]
        except Exception: continue
        n += 1; c[d["l"]] += 1; cl.append(d["cl"]); tk += d["tk"]; last = d
    if n: print(f.split("/")[-1], n, "frames", dict(c.most_common()), "clen med", statistics.median(cl), "turn ok", f"{100*tk/n:.0f}%", "n", last["n"])
