"""t3/check/turnsign.py RUN.jsonl ...: Turn frames, sign vs truth bearing where |truth bearing| > 15 deg (seen < 0.5 s);
and seen frames where the body did not turn although |truth bearing| > 10 deg."""
import sys, json, math
import numpy as np
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if l.startswith('{"')]
    F = [f["follow"] for f in R if f.get("follow") and f["follow"].get("kind") == "follow" and f["follow"].get("act")]
    x = [(1 if f["act"] == "Turn(1.0)" else -1) * f["brg_t"] for f in F if f["act"].startswith("Turn") and 0 <= f.get("unseen", -1) < 0.5 and abs(f["brg_t"]) > math.radians(15)]
    wrong = [f for f in F if f["act"].startswith("Turn") and 0 <= f.get("unseen", -1) < 0.5 and abs(f["brg_t"]) > math.radians(15) and (1 if f["act"] == "Turn(1.0)" else -1) * f["brg_t"] < 0]
    hold = sum(1 for f in wrong if (f.get("est") or {}).get("hold"))
    obs = [f for f in F if f.get("obs") and not f["obs"]["wrong"]]
    big = [f for f in obs if abs(f["brg_t"]) > math.radians(8)]
    print(f"{run}: turn sign right (seen<0.5 s, |brg|>15 deg) {np.mean(np.array(x) > 0):.0%} of {len(x)}; wrong {len(wrong)} (|brg| med {np.degrees(np.median([abs(f['brg_t']) for f in wrong])) if wrong else 0:.0f} deg); seen frames with |brg|>8 deg {len(big)}/{len(obs)} of which turning {np.mean([f['act'].startswith('Turn') for f in big]) if big else 0:.0%}")
