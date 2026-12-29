"""stuck_stats.py TAG...: per run, how much time the robot spends boxed in.
fa_stuck: episodes where logged free_ahead <= 0.125 for > 2 s continuously (count, total s, longest s);
esc: Escape/TurnAway episodes (frames in either mode, gaps < 0.5 s merged): count, total s, longest s;
short goals: goals that ended within 2 s of starting (spin excluded); try_fail by reason; penalised events (log)."""
import json, re, sys
from pathlib import Path
G = Path("/Users/samsung-pc/MicroduckLab/nav_work/nav/g")

def episodes(ts, flags, min_len=0.0, gap=0.0):
    """runs of flagged frames; a run continues across unflagged stretches shorter than gap (s); kept if > min_len."""
    eps = []; st = last = None
    for t, f in zip(ts, flags):
        if not f: continue
        if st is not None and t - last > gap + 0.15:
            eps.append((st, last)); st = None
        if st is None: st = t
        last = t
    if st is not None: eps.append((st, last))
    return [(a, b) for a, b in eps if b - a > min_len]

def stats(tag):
    R = [json.loads(l) for l in open(G / f"{tag}.jsonl")]
    ts = [r["t"] for r in R]
    fa = episodes(ts, [r["free_ahead"] <= 0.125 for r in R], 2.0)
    esc = episodes(ts, [r["mode"].startswith(("Escape", "TurnAway")) for r in R], 0.0, 0.5)
    ex = [json.loads(l) for l in open(G / f"{tag}.explore.jsonl")]
    res = [e for e in ex if "result" in e]
    short = sum(1 for e in res if e["s"] < 2.0 and e["kind"] != "spin")
    tf = {}
    for e in res:
        if e["result"] == "try_fail": tf[e["try_why"]] = tf.get(e["try_why"], 0) + 1
    log = (G / f"{tag}.log").read_text() if (G / f"{tag}.log").exists() else ""
    pen = re.search(r"penalised collision events (\d+)", log)
    m = re.search(r"coverage of reachable floor ([\d.]+)%", log)
    return dict(tag=tag, dur=ts[-1], cov=m.group(1) if m else "?", fa_n=len(fa), fa_s=sum(b - a for a, b in fa), fa_max=max([b - a for a, b in fa] or [0]),
                esc_n=len(esc), esc_s=sum(b - a for a, b in esc), esc_max=max([b - a for a, b in esc] or [0]),
                esc_long=sum(1 for a, b in esc if b - a > 3), short=short, goals=len(res), tf=tf, pen=pen.group(1) if pen else "?",
                fa_list=[(round(a, 1), round(b - a, 1)) for a, b in fa])

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if not (G / f"{tag}.jsonl").exists(): print(tag, "missing"); continue
        s = stats(tag)
        print(f"{s['tag']:12s} dur {s['dur']:6.0f} cov {s['cov']:>5} pen {s['pen']} | fa<=.125>2s: n {s['fa_n']:2d} tot {s['fa_s']:5.1f} max {s['fa_max']:4.1f} | esc/turnaway: n {s['esc_n']:3d} tot {s['esc_s']:6.1f} max {s['esc_max']:5.1f} >3s {s['esc_long']:2d} | goals {s['goals']:3d} short<2s {s['short']:2d} | try_fail {s['tf']}")
        if "-v" in sys.argv[0:0]: print(s["fa_list"])
