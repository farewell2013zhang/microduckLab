"""t4/groupmean.py LOG.txt ...: mean / range per group (tag prefix before _l_ / _u_ / _s) of in view, in follow goals,
walking, losses > 10 s, penalised collisions."""
import sys, re, collections
G = collections.defaultdict(list)
for f in sys.argv[1:]:
    s = open(f).read()
    m = re.search(r"== (\S+): window", s)
    if not m: continue
    tag = m.group(1); grp = re.sub(r"_s\d+$", "", tag)
    num = lambda p: float(re.search(p, s).group(1)) if re.search(p, s) else float("nan")
    G[grp].append((num(r"in view ([0-9.]+)%  locked"), num(r"in follow goals ([0-9.]+)%"), num(r"walking ([0-9.]+)%"), num(r">10 s: ([0-9]+)"), num(r"penalised collision events ([0-9]+)")))
for g, v in sorted(G.items()):
    import numpy as np
    a = np.array(v)
    print(f"{g:10s} n{len(v)}  in view {np.nanmean(a[:,0]):5.1f}% ({np.nanmin(a[:,0]):.1f}-{np.nanmax(a[:,0]):.1f})  follow goals {np.nanmean(a[:,1]):5.1f}%  walking {np.nanmean(a[:,2]):5.1f}%  loss>10 {np.nanmean(a[:,3]):4.1f}  pen.coll {int(np.nansum(a[:,4]))}")
