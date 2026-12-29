"""t4/walk_dir.py RUN.jsonl: frames walking to a viewpoint (act Walk): share where the walking direction (body heading
when moving forward) differs > 20 deg from the head (target) direction, and the ToF-seen floor ahead there."""
import sys, json, math
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
R = [json.loads(l) for l in open(sys.argv[1]) if '"follow"' in l]
n = conf = fwd = 0
for f in R:
    fo = f.get("follow") or {}
    if fo.get("act") != "Walk" or not fo.get("head"): continue
    n += 1
    if f.get("vx", 0) > 0.05:
        fwd += 1
        if abs(fo["head"]["j"]) > math.radians(20): conf += 1
print(f"walk frames {n}, moving forward {fwd}, of them head > 20 deg off the body {conf} ({conf / max(fwd, 1):.0%}); blind frames {sum(1 for f in R if (f.get('follow') or {}).get('blind') is not None)}")
