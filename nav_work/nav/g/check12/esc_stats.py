"""esc_stats.py: Escape / TurnAway time and episodes per 1000 s, g10 vs g12, L3 seeds 8-13 (planner act = mode field).
episode = frames in Escape or TurnAway, gaps < 0.5 s merged. 'drv' = frames where the planner's command was applied
(not overridden by try route steering: try goal and vx==0.2, or Escape with vx==0, or TurnAway with vx>0).
min clearance not recomputed. turnaway flips = TurnAway frames (vx 0, |vyaw| 0.8, planner-driven) whose turn sign
differs from the previous such frame in the same episode."""
import json
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g")
def eps(ts, fl, gap=0.5):
    out = []; st = last = None
    for t, f in zip(ts, fl):
        if not f: continue
        if st is not None and t - last > gap + 0.15: out.append((st, last)); st = None
        if st is None: st = t
        last = t
    if st is not None: out.append((st, last))
    return out
def dt_sum(R, pred):
    s = 0.0
    for a, b in zip(R, R[1:]):
        if pred(a): s += min(b["t"] - a["t"], 0.2)
    return s
tot = {}
for tag in ["g10", "g12"]:
    for sd in [8, 10, 12, 9, 11, 13]:
        run = f"{tag}_s{sd}L3"
        R = [json.loads(l) for l in open(G / f"{run}.jsonl")]
        ts = [r["t"] for r in R]; dur = ts[-1]
        isE = lambda r: r["mode"].startswith("Escape"); isT = lambda r: r["mode"].startswith("TurnAway")
        over = lambda r: r["nav"].get("kind") == "try" and (abs(r["vx"] - 0.2) < 1e-9 or (isE(r) and r["vx"] == 0) or (isT(r) and r["vx"] > 0))
        E = eps(ts, [isE(r) or isT(r) for r in R])
        tE, tT = dt_sum(R, isE), dt_sum(R, isT)
        tO = dt_sum(R, lambda r: (isE(r) or isT(r)) and over(r))
        flips = 0; prev = None; lastt = -9
        for r in R:
            if isT(r) and not over(r) and r["vx"] == 0 and abs(abs(r["vyaw"]) - 0.8) < 1e-6:
                sg = 1 if r["vyaw"] > 0 else -1
                if prev is not None and r["t"] - lastt < 0.65 and sg != prev: flips += 1
                prev, lastt = sg, r["t"]
        lon = max([b - a for a, b in E] or [0])
        k = 1000 / dur
        print(f"{run:11s} dur {dur:6.0f} | episodes {len(E):3d} ({len(E)*k:5.1f}/1000s) | Escape {tE:5.1f}s TurnAway {tT:5.1f}s total {(tE+tT)*k:5.1f}s/1000s | longest {lon:4.1f}s | >3s {sum(1 for a,b in E if b-a>3)} | overridden by try {tO:4.1f}s | TurnAway sign flips {flips}")
        t = tot.setdefault(tag, [0, 0, 0, 0, 0, 0]); t[0] += dur; t[1] += len(E); t[2] += tE; t[3] += tT; t[4] += tO; t[5] += flips
for tag, t in tot.items():
    k = 1000 / t[0]
    print(f"{tag} all: {t[0]:.0f}s, episodes {t[1]} = {t[1]*k:.1f}/1000s, Escape {t[2]*k:.1f} + TurnAway {t[3]*k:.1f} = {(t[2]+t[3])*k:.1f} s/1000s, overridden {t[4]:.1f}s, flips {t[5]}")
