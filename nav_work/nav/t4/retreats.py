"""t4/retreats.py RUN.jsonl: each retreat (FOLLOW_CLOSE): trigger, duration, distance walked (truth), truth distance to
the mover at start / end, share of frames with the mover in view and with its true bearing within +-100 deg of the
body heading, the chosen heading relative to the target bearing."""
import sys, json, math
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
R = [json.loads(l) for l in open(sys.argv[1]) if '"follow"' in l]
ep = {}
for f in R:
    fo = f.get("follow") or {}
    r = fo.get("retreat")
    if not r: continue
    ep.setdefault(r["t0"], []).append((f, fo, r))
for t0, fr in ep.items():
    a, b = fr[0][0], fr[-1][0]
    walked = sum(math.hypot(y[0]["truth"][0] - x[0]["truth"][0], y[0]["truth"][1] - x[0]["truth"][1]) for x, y in zip(fr[:-1], fr[1:]))
    iv = sum(1 for x in fr if x[1]["in_view"]) / len(fr)
    w100 = sum(1 for x in fr if abs(w(x[1]["brg_t"])) <= math.radians(100)) / len(fr)
    phi = fr[-1][2]["phi"]; aim = fr[0][1].get("aim")
    rel = math.degrees(w(aim - phi)) if (phi is not None and aim is not None and phi == phi) else float("nan")
    print(f"t0 {t0:6.1f} {fr[0][2]['why']:5s} {b['sim_t'] - a['sim_t']:4.1f} s walked {walked:.2f} m dist {a['follow']['dist_t']:.2f} -> {b['follow']['dist_t']:.2f} in view {iv:.0%} within 100 deg {w100:.0%} target rel heading {rel:+.0f} deg")
