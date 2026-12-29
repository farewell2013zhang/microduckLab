"""t34/prune34.py SEEDS: disk saver during the online queue. Among the finished t34v runs that still have frames, keep the frames only of the
runs drawl34.py could pick (longest wrong-lock run, longest lost-kept run, the 'worse' seed by drawl34's order) and of runs that fell;
delete the other t34v frame dirs (and draw/draw_TAG_live). Rolling maxima -> drawl34 at the end picks the same runs as with all frames."""
import sys, os, re, shutil, subprocess
sys.argv = [sys.argv[0], sys.argv[1]]
import numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'; RD = f'{O}/runs'
src = open(f'{O}/drawl34.py').read().split('\nW, L = [], []')[0]   # helpers only (runs, masks), no drawing
g = {}; exec(compile(src, 'drawl29_helpers', 'exec'), g)
runs, masks = g['runs'], g['masks']
S = [int(x) for x in sys.argv[1].split(',')]
have = [s for s in S if os.path.isdir(f'{RD}/t34v_l_s{s}_frames') and os.path.exists(f'{O}/truth/frames_t34v_l_s{s}_live_v19.npz')]
keep = set(); W = []; L = []
for s in have:
    w, l, _ = masks(f't34v_l_s{s}'); W += [(n, i, s) for n, i in runs(w)]; L += [(n, i, s) for n, i in runs(l)]
if W: keep.add(max(W)[2])
if L: keep.add(max(L)[2])
best = None
for s in have:
    b, v = f't34b_l_s{s}', f't34v_l_s{s}'
    if not os.path.exists(f'{O}/truth/frames_{b}_live_v19.npz'): continue
    wb, lb, Qb = masks(b); wv, lv, Qv = masks(v)
    k3 = lambda Q, l: 100 * (1 - l.sum() / max(1, Q['m3'].sum()))
    dk = k3(Qv, lv) - k3(Qb, lb); da = 100 * wv.sum() / max(1, Qv['trk'].sum()) - 100 * wb.sum() / max(1, Qb['trk'].sum())
    for kind, d in (('kept3', -dk), ('aw', da)):
        if d > 0 and (best is None or (kind == 'kept3' and best[0] == 'aw') or (kind == best[0] and d > best[1])): best = (kind, d, s)
if best: keep.add(best[2])
for s in have:
    tag = f't34v_l_s{s}'
    fell = sum(1 for l in open(f'{RD}/log_{tag}.txt') if re.match(rf'^\| {tag} \| [1-9]', l)) if os.path.exists(f'{RD}/log_{tag}.txt') else 0
    if s in keep or fell: continue
    shutil.rmtree(f'{RD}/{tag}_frames', ignore_errors=True); shutil.rmtree(f'{O}/draw/draw_{tag}_live', ignore_errors=True)
print('prune34: keep', sorted(keep), 'best', best, 'had', have)
