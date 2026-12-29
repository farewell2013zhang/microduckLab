# lock segments from a live sidecar file: python segs.py TAG [T0 T1]
import sys, json, collections
tag = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else -1; t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
L = [json.loads(l) for l in open(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.live.jsonl")]
L = [d for d in L if t0 <= d['sim_t'] <= t1]
segs = []; cur = None
for d in L:
    on = d['st'] in ('track', 'observe')
    if on and (cur is None or d['id'] != cur['id']):
        cur = dict(id=d['id'], s=d['sim_t'], e=d['sim_t'], n=0, obs=0, hold=0, path=d['path'], tr=[], ends=None); segs.append(cur)
    if on:
        cur['e'] = d['sim_t']; cur['n'] += 1; cur['obs'] += d['st'] == 'observe'
        if d['tr']: cur['tr'].append(d['tr'])
        if d['tr'] and 'hold' in d['tr']: cur['hold'] += 1
    elif cur is not None and cur['ends'] is None:
        cur['ends'] = (d['st'], d['tr']); 
    if not on: cur = None if cur is None or cur['ends'] else cur
sts = collections.Counter(d['st'] for d in L)
print(tag, f"{t0}-{t1}", "rows", len(L), dict(sts), "segments", len(segs))
for s in segs if '-v' in sys.argv else []:
    print(f" id{s['id']} {s['s']:.1f}-{s['e']:.1f} n={s['n']} obs={s['obs']} hold={s['hold']} path={s['path']} tr0={s['tr'][:1]} trN={s['tr'][-1:]} end={s['ends']}")
