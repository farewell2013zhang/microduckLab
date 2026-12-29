"""t6z/final_t6z.py (copy of t7s/final7.py; base t7a from t7s/runs, t6z* from t6z/runs, plus no-go columns from t6z/nogo_score.py with t6z/zones_a.json) -- t6s/final6.py TAG [TAG2 ...] [--base t5d,t5c2]: per-run table of T6s runs (t6s/runs) against the base configs
(t5d in t5/runs, t5c2 in t5b/runs) on the same seeds / movers: falls, min truth distance to the stairwell (all goals /
follow goals), seconds within 0.5 / 0.25 m of it, in view (window % and s), in follow goals %, losses > 10 s,
penalised collisions, node error, coverage, and for T6s runs the drop-safety counters (glances / of them stopping,
refused walks unconfirmed / near a drop, refused turns, walk-outs, viewpoints given up). Means per config at the end."""
import sys, re, glob, os, json, subprocess, statistics as st
N = "/Users/samsung-pc/MicroduckLab/nav_work/nav"
PY = os.path.expanduser("~/MicroduckLab/.venvs/vision-sim/bin/python")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
base = ["t7a", "t7a0"]
for a in sys.argv[1:]:
    if a.startswith("--base="): base = [b for b in a[7:].split(",") if b]
DIRS = {"t7a": f"{N}/t7s/runs", "t7a0": f"{N}/t6z/runs"}
def rdir(tag): return DIRS.get(tag, f"{N}/t6z/runs")
def g(p, s, k=1):
    m = re.search(p, s); return m.group(k) if m else None
def row(f):
    s = open(f).read(); d = {}
    T = g(r"window ([0-9.]+) s from", s); iv = g(r"in view ([0-9.]+)%  locked", s)
    d["iv_s"] = float(iv) * float(T) / 100 if T and iv else None; d["iv"] = float(iv) if iv else None
    ivf = g(r"in view in follow goals ([0-9.]+)%", s); d["ivf"] = float(ivf) if ivf else None
    for k, p in [("l10", r">10 s: ([0-9]+)"), ("pen", r"penalised collision events ([0-9]+)"), ("ne_m", r"node error after fit mean ([0-9.]+)"),
                 ("ne_x", r"node error after fit mean [0-9.]+ max ([0-9.]+)"), ("cov", r"coverage of reachable floor ([0-9.]+)%")]:
        v = g(p, s); d[k] = float(v) if v else None
    d["fall"] = int("FALLEN" in s)
    return d
_risk = {}
def risk(jl):
    if jl not in _risk:
        out = subprocess.run([PY, f"{N}/t6s/droprisk.py", "--tsv", jl], capture_output=True, text=True).stdout.strip().split("\n")[-1].split("\t")
        _risk[jl] = {"min": float(out[2]), "minf": float(out[3]), "s05": float(out[6]), "s025": float(out[7])}
    return _risk[jl]
_ng = {}
def ngo(jl):
    if jl not in _ng:
        o = subprocess.run([PY, f"{N}/t6z/nogo_score.py", "--tsv", f"{N}/t6z/zones_a.json", jl], capture_output=True, text=True).stdout.strip().split("\n")[-1].split("\t")
        _ng[jl] = f"{o[1]}/{o[3]} | {float(o[5]):.2f}/{float(o[6]):.2f}"
    return _ng[jl]
def dsc(jl):
    last = None
    for l in open(jl):
        if '"ds"' in l:
            try: last = json.loads(l).get("ds")
            except Exception: pass
    return last["n"] if last else None
fmt = lambda v, f="%.1f": "-" if v is None else f % v
print("| run | zone entries body/foot | min dist body/foot m | falls | min drop m (follow) | s <0.5 / <0.25 m | in view % (s) | in follow % | loss>10 s | pen. coll. | node err mean/max cm | coverage % | DS glance(stop) / refuse walk unconf,drop / turn / walkout / vp drop |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
acc = {}
tags = args
logs = sorted({os.path.basename(f)[len(f"log_{tags[0]}_"):-4] for f in glob.glob(f"{N}/t6z/runs/log_{tags[0]}_?_s*.txt")}, key=lambda x: (int(x.split("_s")[1]), x))
for mv_s in logs:
    for t_ in base + tags:
        lf = f"{rdir(t_)}/log_{t_}_{mv_s}.txt"; jl = f"{rdir(t_)}/{t_}_{mv_s}.jsonl"
        if not os.path.exists(lf) or not os.path.exists(jl): continue
        d = row(lf); d.update(risk(jl)); acc.setdefault(t_, []).append(d)
        n = None
        dstr = f"{n[0]}({n[1]}) / {n[2]},{n[3]} / {n[4]} / {n[5]} / {n[6]}" if n else ""
        print(f"| {t_}_{mv_s} | {ngo(jl)} | {d['fall']} | {d['min']:.2f} ({d['minf']:.2f}) | {d['s05']:.0f} / {d['s025']:.0f} | {fmt(d['iv'])} ({fmt(d['iv_s'], '%.0f')}) | {fmt(d['ivf'])} | {fmt(d['l10'], '%.0f')} | {fmt(d['pen'], '%.0f')} | {fmt(d['ne_m'])}/{fmt(d['ne_x'])} | {fmt(d['cov'])} | {dstr} |")
def m(L, k):
    v = [x[k] for x in L if x[k] is not None]; return st.mean(v) if v else None
for t_ in base + tags:
    L = acc.get(t_, [])
    if not L: continue
    print(f"| MEAN {t_} (n {len(L)}) | | | sum {sum(x['fall'] for x in L)} | min {min(x['min'] for x in L):.2f} ({min(x['minf'] for x in L):.2f}), mean {m(L, 'min'):.2f} | {m(L, 's05'):.0f} / {m(L, 's025'):.0f} | {fmt(m(L, 'iv'))} ({fmt(m(L, 'iv_s'), '%.0f')}) | {fmt(m(L, 'ivf'))} | {fmt(m(L, 'l10'))} | sum {sum(x['pen'] or 0 for x in L):.0f} | {fmt(m(L, 'ne_m'))}/max {max([x['ne_x'] for x in L if x['ne_x']] or [0]):.1f} | {fmt(m(L, 'cov'))} | |")
