"""t77/pickflick77.py: the sequence where T76 flickers most (largest sum of out-of-truth symmetric difference, twin + sim final, from
res/fl_*_T78.json, dir 0 = T76) -> 'ST TAG A B' (sim: whole clip; twin: 120-frame window with the most T76 flicker)."""
import json, glob, pickle, sys
best = None
for st, fn in (('fresh59', 'res/fl_twin_T78.json'), ('sim', 'res/fl_sim_T78.json')):
    d = json.load(open(fn))
    for tag, pt in d['per_tag'].items():
        v = pt[0]['sd']
        if best is None or v > best[0]: best = (v, st, tag)
_, st, tag = best
if st == 'sim': print(st, tag, 0, 166)
else:
    sys.argv = ['x', st, 'x', 'x', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t76/out/final_T76/fresh59', '--', tag]
    # twin: pick the 120-frame window by recomputing per-frame flicker is costly; use the frames with T76 output, window with most regions changing
    import numpy as np
    fr = {}
    for fn in sorted(glob.glob(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t76/out/final_T76/fresh59/{tag}_*.pkl')):
        A = pickle.load(open(fn, 'rb'))
        for f, v in A['frames'].items(): fr[f] = sum(int(np.unpackbits(p).sum()) for _, p in v)
    fs = sorted(fr); ch = {f: abs(fr[f] - fr.get(f - 1, fr[f])) for f in fs}
    a = max(fs, key=lambda f0: sum(ch.get(f, 0) for f in range(f0, f0 + 120))); print(st, tag, a, a + 119)
