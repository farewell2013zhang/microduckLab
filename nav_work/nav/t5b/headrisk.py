"""t5b/headrisk.py RUN.jsonl ...: seconds with the body moving (vx > 0.05 or |vyaw| > 0.3) and |measured head yaw| > 1.0 / 1.2 rad, and
with a body turn against the head side (vyaw sign opposite to head yaw, |head| > 1.0); falls (run log FALLEN)."""
import sys, json
for run in sys.argv[1:]:
    a = b = c = 0.0; prev = None
    for l in open(run):
        try: r = json.loads(l)
        except Exception: continue
        f = r.get("follow") or {}; h = f.get("head")
        t = r.get("sim_t")
        if prev is not None and h:
            dt = min(t - prev, 0.5); j = h["j"]; vx = r.get("vx") or 0; vy = r.get("vyaw") or 0
            if vx > 0.05 or abs(vy) > 0.3:
                if abs(j) > 1.0: a += dt
                if abs(j) > 1.2: b += dt
                if abs(j) > 1.0 and abs(vy) > 0.3 and vy * j < 0: c += dt
        prev = t
    log = run.replace(run.split("/")[-1], "log_" + run.split("/")[-1].replace(".jsonl", ".txt"))
    try: fell = "FALLEN" in open(log).read()
    except Exception: fell = "?"
    print(f"{run.split('/')[-1]:22s} moving |head|>1.0 {a:5.0f} s  >1.2 {b:5.0f} s  turn against head side {c:5.0f} s  fell {fell}")
