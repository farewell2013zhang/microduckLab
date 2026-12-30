"""t67/dhsum67.py DIR...: sums the T67 deformable-hold counters (bgstat_*.json 'dh') over every tag of the given output dirs."""
import sys, json, glob, collections
t = collections.Counter(); e = collections.Counter()
for d in sys.argv[1:]:
    for fn in glob.glob(f'{d}/bgstat_*.json') + glob.glob(f'{d}/*/bgstat_*.json'):
        x = json.load(open(fn)).get('dh', {})
        for k, v in x.items():
            if k == 'ends': e.update(v)
            else: t[k] += v
print('dh', dict(t), 'ends', dict(e))
