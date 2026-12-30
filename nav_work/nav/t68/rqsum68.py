"""t68/rqsum68.py DIR...: sums the T68 counters (bgstat_*.json 'dg' / 'rq' / 'dh') and the re-acquisition events of the hold logs
(hold_*.jsonl kind=reacq / rq-none) over the given output dirs."""
import sys, os, json, glob, collections
HF = set()
dg = collections.Counter(); rq = collections.Counter(); rf = collections.Counter(); dh = collections.Counter(); ev = collections.Counter(); nw = collections.Counter()
for d in sys.argv[1:]:
    for fn in glob.glob(f'{d}/bgstat_*.json') + glob.glob(f'{d}/*/bgstat_*.json'):
        x = json.load(open(fn)); dg.update(x.get('dg', {}))
        for k, v in x.get('rq', {}).items():
            if k == 'refused': rf.update(v)
            else: rq[k] += v
        for k, v in x.get('dh', {}).items():
            if k != 'ends': dh[k] += v
    HF |= set(glob.glob(f'{d}/hold_*.jsonl') + glob.glob(f'{os.path.dirname(d.rstrip("/"))}/hold_*.jsonl'))
for fn in sorted(HF):
    if True:
        for l in open(fn):
            e = json.loads(l)
            if e.get('kind') == 'reacq': ev['reacq'] += 1; ev['bwd'] += e['nbwd']; ev['fwd'] += e['nfwd']; nw['fwd_end ' + e['fwd_end'].split(' ')[0]] += 1
            elif e.get('kind') == 'rq-none': nw['none ' + ' '.join(e['why'].split(' ')[:2])] += 1
print('dg', dict(dg), '| rq', dict(rq), 'refused', dict(rf), '| events', dict(ev), dict(nw.most_common(12)), '| dh', dict(dh))
