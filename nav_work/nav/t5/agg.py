"""t5/agg.py A_GLOB B_GLOB: mean (and sum for counts) over run logs of two groups, paired by mover+seed (l_s8 ...):
in follow goals %, in view %, losses > 10 s in follow goals, re-see p90, give-ups, penalised collisions, budget shares,
in view of reachable, P(keep 1 s), node error mean, coverage."""
import sys, re, glob
import numpy as np
K = {"in view": r"in view ([0-9.]+)%  locked", "in follow": r"in follow goals ([0-9.]+)%", "loss>10 fol": r"losses > 10 s inside follow goals ([0-9]+)",
     "re-see med": r"re-see median ([0-9.]+) s", "re-see p90": r"re-see median [0-9.]+ s p90 ([0-9.]+) s", "give-ups": r"give-ups ([0-9]+)",
     "pen coll": r"penalised collision events ([0-9]+)", "blocked": r"blocked/far ([0-9.]+)%", "beyond reach": r"beyond reach ([0-9.]+)%",
     "est wrong": r"aim wrong .estimate. ([0-9.]+)%", "iv of reachable": r"unblocked-and-reachable time ([0-9.]+)%", "P keep 1s": r"moving.? ([0-9.]+)%",
     "node err": r"node error after fit mean ([0-9.]+)", "coverage": r"coverage of reachable floor ([0-9.]+)%"}
def load(g):
    out = {}
    for f in glob.glob(g):
        s = open(f).read(); key = re.search(r"_([lug]_s[0-9]+)\.txt$", f).group(1)
        out[key] = {k: float(m.group(1)) if (m := re.search(p, s)) else np.nan for k, p in K.items()}
    return out
A, B = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(A) & set(B))
print("paired runs:", keys)
print("| metric | " + sys.argv[1] + " | " + sys.argv[2] + " | runs better / worse |")
print("|---|---|---|---|")
for k in K:
    a = np.array([A[x][k] for x in keys]); b = np.array([B[x][k] for x in keys])
    hi = k in ("in view", "in follow", "iv of reachable", "P keep 1s", "coverage")
    bw = sum((b > a) if hi else (b < a)); ww = sum((b < a) if hi else (b > a))
    print(f"| {k} | {np.nanmean(a):.1f} | {np.nanmean(b):.1f} | {bw} / {ww} |")
