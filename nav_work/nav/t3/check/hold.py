"""t3/check/hold.py RUN.jsonl ...: Stand frames while holding (target dropped 'still') and the target NOT in view:
truth distance/bearing, mover speed, why not in view; and hold episodes (start, length, how they end)."""
import sys, json, math
from collections import Counter
import numpy as np
for run in sys.argv[1:]:
    R = [json.loads(l) for l in open(run) if l.startswith('{"')]
    F = [f for f in R if f.get("follow") and f["follow"].get("kind") == "follow" and f["follow"].get("act")]
    H = [f["follow"] for f in F if f["follow"]["act"] == "Stand" and (f["follow"].get("est") or {}).get("hold") and not f["follow"]["in_view"]]
    if not H: continue
    d = np.array([h["dist_t"] for h in H]); b = np.degrees(np.abs([h["brg_t"] for h in H])); sp = np.array([h["spd_t"] for h in H])
    c = Counter("fov" if bb > 13.1 else "blocked" for bb in b)
    print(f"{run}: hold+stand+not-in-view {len(H)} frames: truth dist med {np.median(d):.2f}, |brg| med {np.median(b):.0f} deg, mover moving {np.mean(sp > 0.1):.0%}, {dict(c)}")
    # hold episodes over all follow frames
    eps = []; cur = None
    for f in R:
        fo = f.get("follow")
        if not fo: continue
        h = bool((fo.get("est") or {}).get("hold"))
        if h and cur is None: cur = [f["sim_t"], 0, 0, 0]
        if h:
            cur[1] += 1; cur[2] += fo["in_view"]; cur[3] += fo["spd_t"] > 0.1
        if not h and cur is not None:
            eps.append((cur[0], f["sim_t"] - cur[0], cur[2] / cur[1], cur[3] / cur[1], "obs" if fo.get("obs") else ("giveup" if fo.get("gave_up") else "other"))); cur = None
    L = np.array([e[1] for e in eps]) if eps else np.zeros(0)
    print(f"   hold episodes {len(eps)}, length med {np.median(L):.1f} s max {L.max():.0f} s, total {L.sum():.0f} s; mean in-view share {np.mean([e[2] for e in eps]):.0%}, mover moving share {np.mean([e[3] for e in eps]):.0%}; ends {Counter(e[4] for e in eps)}")
    long = [e for e in eps if e[1] > 15]
    for e in long[:6]: print(f"     t {e[0]:.0f} len {e[1]:.0f} s in view {e[2]:.0%} mover moving {e[3]:.0%} end {e[4]}")
