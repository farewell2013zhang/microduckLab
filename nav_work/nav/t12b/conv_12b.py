# t8 copy of t7o/conv_o.py (t8/runs, TRUTH=v score files)
"""t7o/conv_o.py TAG: the live tracker rows (runs/TAG.live.jsonl, one per frame the sidecar processed) onto the recorded
frames (t7/load.py F, rec_cam's own reader; same renders) by render sim time -> runs/TAG.trk_live.jsonl in F order (the
fields t7o/score_ho.py reads). A frame the sidecar skipped gets the previous processed row (what follow had then),
marked 'skip': true. Prints how many frames matched / were skipped / precede the first live row."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t12b/runs'
tag = sys.argv[1]
D = load(tag, RUNS); F = D['F']
L = [json.loads(l) for l in open(f'{RUNS}/{tag}.live.jsonl')]
L = [x for x in L if x['sim_t'] is not None]
ls = np.array([x['sim_t'] for x in L])
out = open(f'{RUNS}/{tag}.trk_live.jsonl', 'w'); nm = ns = npre = 0
for i, st in enumerate(F['sim_t']):
    k = int(np.searchsorted(ls, st + 1e-4)) - 1
    if k < 0:
        r = {'st': 'acquire', 'u': None, 'v': None, 'half': 0, 'score': 0.0, 'misses': 0, 'bb': None, 'net': False, 'rs_ms': 0.0, 'net_ms': 0.0}
        npre += 1; skip = True
    else:
        r = dict(L[k]); skip = abs(ls[k] - st) > 1e-4
        nm += not skip; ns += skip
    r.update(i=i, sim_t=float(st), skip=bool(skip))
    if skip: r['net'] = False
    out.write(json.dumps(r) + '\n')
out.close()
print(tag, 'frames', len(F['sim_t']), 'matched', nm, 'skipped (previous row)', ns, 'before the first live row', npre, 'live rows', len(L))
