"""t32/ana32b.py DIR SFX: S1/truth checks split by h2 (c3m3) on at window end: 039 held / wrong / lost / seg_fail (potential gain vs risk)."""
import sys, json, glob, collections
D, sfx = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ''
for net in ('surface', 'be7f', 'none'):
    fs = [f for f in sorted(glob.glob(f'{D}/*_{net}{sfx}.jsonl'))]
    q = [json.loads(l) for f in fs for l in open(f)]; q = [r for r in q if r['kind'] == 'S1' and r['seed'] == 'truth']
    if not q: continue
    cls = lambda r: 'seg_fail' if r['oc'] == 'seg_fail' else ('held' if (r['ov_truth'] or 0) >= 0.5 else 'wrong') if r['oc'] in ('still', 'mov') else 'lost'
    for h in (False, True):
        b = [r for r in q if r['h2_on'] == h]; c = collections.Counter(cls(r) for r in b)
        he = sum(1 for r in b if cls(r) == 'held' and r['states'][-1] == 'T')
        print(f'{net}{sfx} recs {len(fs)} h2_on_end={h} n={len(b)}: held {c["held"]} (still tracking at end {he}) wrong {c["wrong"]} lost {c["lost"]} seg_fail {c["seg_fail"]}')
    q2 = [json.loads(l) for f in fs for l in open(f)]; q2 = [r for r in q2 if r['kind'] == 'S1' and r['seed'] == 'h2']
    c = collections.Counter(cls(r) for r in q2)
    he = sum(1 for r in q2 if cls(r) == 'held' and r['states'][-1] == 'T')
    print(f'{net}{sfx} S1/h2 n={len(q2)}: held {c["held"]} (tracking at end {he}) wrong {c["wrong"]} lost {c["lost"]} seg_fail {c["seg_fail"]}; h2 on at end {sum(r["h2_on"] for r in q2)}')
