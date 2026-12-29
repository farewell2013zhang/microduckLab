"""t5/search_an.py RUN.jsonl [MIN_S]: one line per loss (mover truth leaves the camera view) inside follow goals lasting
>= MIN_S (default 3 s): start t, duration, how it ended (re-seen / give-up / veto / run end), the search labels in
order with their seconds, hidden regions walked to, ToF cues, unseen-hold, and the estimate error at the end."""
import sys, json, math
run = sys.argv[1]; mn = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
R = [json.loads(l) for l in open(run)]
R = [f for f in R if f.get("follow")]
k = 1
while k < len(R):
    a, b = R[k - 1], R[k]
    if a["follow"]["in_view"] and not b["follow"]["in_view"] and b["follow"].get("kind") == "follow":
        j = k
        while j < len(R) and not R[j]["follow"]["in_view"]:
            j += 1
        seg = R[k:j]
        du = (R[min(j, len(R) - 1)]["t"] - b["t"])
        if du >= mn:
            end = "run end" if j >= len(R) else "re-seen"
            if any(f["follow"].get("gave_up") for f in seg): end = "give-up"
            if any((f["follow"].get("t5") or {}).get("veto") for f in seg): end = "veto"
            labs, cur, t0 = [], None, b["t"]
            for f in seg:
                l = (f["follow"].get("srch") or {}).get("lbl") or ("hold" if (f["follow"].get("est") or {}).get("hold") else f["follow"].get("kind"))
                if l != cur:
                    if cur is not None: labs.append(f"{cur}:{f['t'] - t0:.0f}")
                    cur, t0 = l, f["t"]
            if cur is not None: labs.append(f"{cur}:{seg[-1]['t'] - t0:.0f}")
            kinds = sorted({f["follow"].get("kind") for f in seg})
            print(f"t={b['t']:.0f} {du:5.1f} s {end:8s} kinds {kinds} | {' '.join(labs)[:300]}")
        k = j
    else:
        k += 1
