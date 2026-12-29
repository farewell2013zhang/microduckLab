"""t1/score.py GEN.jsonl EST.jsonl [GEN2 EST2 ...] - design 055 T1 scoring: target estimate error (odometry frame) by state.
States: seen (tracker locked and right), wrong (wrong lock), hold (dropped for standing still), lost by time since the
last observation (0-2, 2-5, 5-15, 15-60 s). Error of the main mode and of the mean; share < 0.5 m and < 1 m; share of
frames whose truth lies within 2 x spread of the mean (is the spread honest)."""
import sys, json, math
import numpy as np

rows = []
for gf, ef in zip(sys.argv[1::2], sys.argv[2::2]):
    G = [json.loads(l) for l in open(gf)]
    E = [json.loads(l) for l in open(ef)]
    last_obs = None
    for g, e in zip(G, E):
        if g["obs"] is not None:
            last_obs = g["t"]
        if not e["active"]:
            continue
        tr = g["truth_tgt"]
        em = math.hypot(e["mode"][0] - tr[0], e["mode"][1] - tr[1])
        ea = math.hypot(e["mean"][0] - tr[0], e["mean"][1] - tr[1])
        if g["obs"] is not None:
            st = "wrong" if g["obs"].get("wrong") else "seen"
        elif e["hold"]:
            st = "hold"
        else:
            dt = g["t"] - last_obs if last_obs is not None else 1e9
            st = "lost 0-2s" if dt < 2 else "lost 2-5s" if dt < 5 else "lost 5-15s" if dt < 15 else "lost 15-60s"
        rows.append((st, em, ea, ea < 2 * e["spread"] + 0.05, g["tgt_speed"]))

print(f"{'state':12s} {'frames':>7s} {'mode med':>9s} {'p90':>6s} {'<0.5m':>6s} {'<1m':>6s} {'mean med':>9s} {'honest':>7s}")
for st in ["seen", "wrong", "hold", "lost 0-2s", "lost 2-5s", "lost 5-15s", "lost 15-60s"]:
    R = [r for r in rows if r[0] == st]
    if not R:
        continue
    em = np.array([r[1] for r in R]); ea = np.array([r[2] for r in R]); ho = np.array([r[3] for r in R])
    print(f"{st:12s} {len(R):7d} {np.median(em):9.2f} {np.percentile(em, 90):6.2f} {np.mean(em < 0.5):6.0%} {np.mean(em < 1):6.0%} {np.median(ea):9.2f} {ho.mean():7.0%}")
