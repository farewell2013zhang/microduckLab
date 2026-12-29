"""t6s/snap2json.py RUN.jsonl GOAL OUT.json: the real local-map snapshot RUN.jsonl.mapGOAL as the JSON draw_mapstate.py
reads (odometry / truth of that goal's last frame)."""
import sys, json
run, gi, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
last = None
for l in open(run):
    try: q = json.loads(l)
    except Exception: continue
    if q.get("goal") == gi and q.get("truth") and q.get("odom"): last = q
org = [int(v) for v in open(f"{run}.map{gi}.org").read().split()]
cells = list(open(f"{run}.map{gi}", "rb").read())
json.dump({"centre": [org[0] * 0.05, org[1] * 0.05], "res": 0.05, "side": 200, "cells": cells, "odom": last["odom"], "truth": last["truth"], "sim_t": last["sim_t"], "free_len": last.get("free_ahead", -1), "nearest": None}, open(out, "w"))
