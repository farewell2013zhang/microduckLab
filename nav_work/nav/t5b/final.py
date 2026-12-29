"""t5b/final.py TAG [BASE=t5d]: per-run table TAG vs BASE (t5/runs) on the seeds/movers TAG has, plus means; failure images."""
import sys, re, glob, os
tag = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else "t5d"
def g(p, s, k=1):
    m = re.search(p, s); return m.group(k) if m else None
def row(f):
    s = open(f).read(); d = {}
    T = g(r"window ([0-9.]+) s from", s); iv = g(r"in view ([0-9.]+)%  locked", s)
    d["iv_s"] = float(iv) * float(T) / 100 if T and iv else None; d["iv"] = float(iv) if iv else None
    ivf = g(r"in view in follow goals ([0-9.]+)%", s); tf = g(r"in view in follow goals [0-9.]+% \(([0-9.]+) s\)", s)
    d["ivf"] = float(ivf) if ivf else None; d["ivf_s"] = float(ivf) * float(tf) / 100 if ivf and tf else None; d["tf"] = float(tf) if tf else None
    for k, p in [("blk", r"blocked/far ([0-9.]+)%"), ("l10", r">10 s: ([0-9]+)"), ("l10f", r"losses > 10 s inside follow goals ([0-9]+)"), ("rs_med", r"re-see median ([0-9.]+) s"),
                 ("rs_p90", r"re-see median [0-9.]+ s p90 ([0-9.]+) s"), ("gu", r"give-ups ([0-9]+)"), ("pen", r"penalised collision events ([0-9]+)"),
                 ("ne_m", r"node error after fit mean ([0-9.]+)"), ("ne_x", r"node error after fit mean [0-9.]+ max ([0-9.]+)"), ("cov", r"coverage of reachable floor ([0-9.]+)%")]:
        v = g(p, s); d[k] = float(v) if v else None
    d["fall"] = int("FALLEN" in s)
    return d
fmt = lambda v, f="%.1f": "-" if v is None else f % v
print(f"| run | in view window % (s) | in follow goals % (s of s) | blocked % | loss>10 s (in follow) | re-see med/p90 s | give-ups | pen. coll. | falls | node err mean/max cm | coverage % |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
acc = {tag: [], base: []}
for f in sorted(glob.glob(f"t5b/runs/log_{tag}_?_s*.txt"), key=lambda x: (int(x.split("_s")[-1][:-4]), x)):
    mv_s = f.split(f"log_{tag}_")[1][:-4]
    bf = f"t5/runs/log_{base}_{mv_s}.txt"
    for t_, ff in ((base, bf), (tag, f)):
        if not os.path.exists(ff): continue
        d = row(ff); acc[t_].append(d)
        print(f"| {t_}_{mv_s} | {fmt(d['iv'])} ({fmt(d['iv_s'], '%.0f')}) | {fmt(d['ivf'])} ({fmt(d['ivf_s'], '%.0f')} of {fmt(d['tf'], '%.0f')}) | {fmt(d['blk'])} | {fmt(d['l10'], '%.0f')} ({fmt(d['l10f'], '%.0f')}) | {fmt(d['rs_med'])}/{fmt(d['rs_p90'])} | {fmt(d['gu'], '%.0f')} | {fmt(d['pen'], '%.0f')} | {d['fall']} | {fmt(d['ne_m'])}/{fmt(d['ne_x'])} | {fmt(d['cov'])} |")
import statistics as st
def m(L, k):
    v = [x[k] for x in L if x[k] is not None]; return st.mean(v) if v else None
for t_ in (base, tag):
    L = acc[t_]
    print(f"| MEAN {t_} (n {len(L)}) | {fmt(m(L, 'iv'))} ({fmt(m(L, 'iv_s'), '%.0f')}) | {fmt(m(L, 'ivf'))} ({fmt(m(L, 'ivf_s'), '%.0f')} of {fmt(m(L, 'tf'), '%.0f')}) | {fmt(m(L, 'blk'))} | {fmt(m(L, 'l10'))} ({fmt(m(L, 'l10f'))}) | {fmt(m(L, 'rs_med'))}/{fmt(m(L, 'rs_p90'))} | {fmt(m(L, 'gu'))} | sum {sum(x['pen'] or 0 for x in L):.0f} | sum {sum(x['fall'] for x in L)} | {fmt(m(L, 'ne_m'))}/max {max([x['ne_x'] for x in L if x['ne_x']] or [0]):.1f} | {fmt(m(L, 'cov'))} |")
