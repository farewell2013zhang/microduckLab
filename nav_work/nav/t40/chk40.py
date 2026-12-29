"""t40/chk40.py ARM MODEL THR TAG..: gated replay rows (t40/out/TAG.trk_rp_ARM.jsonl) vs the exact proxy (BSCORE=log features of the plain
c3m3 replay + the same model / threshold): reported-track frames must be identical; also all non-st fields vs c3c rows."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t40'); import fit40 as F
arm, model, thr = sys.argv[1], sys.argv[2], float(sys.argv[3]); M = json.load(open(model)); tot = 0
for tag in sys.argv[4:]:
    S = F.load(tag); rep, _ = F.gate(S, F.predict(M, S['x']), thr); prox = S['trk'] & rep
    rows = [json.loads(l) for l in open(f'{F.N}/t40/out/{tag}.trk_rp_{arm}.jsonl')]; base = [json.loads(l) for l in open(f'{F.N}/t28/out/{tag}.trk_rp_c3c.jsonl')]
    g = np.array([r['st'] == 'track' for r in rows])[:len(prox)]
    other = sum(1 for a, b in zip(rows, base) if any(a.get(k) != b.get(k) for k in ('u', 'v', 'id', 'path', 'tr', 'bb', 'hits')) or (a['st'] != b['st'] and not (a['st'] == 'defer' and b['st'] == 'track')))
    d = int((g != prox).sum()); tot += d + other
    print(tag, 'track frames gated', int(g.sum()), 'proxy', int(prox.sum()), 'diffs', d, 'other-field diffs', other, flush=True)
print('TOTAL DIFFS', tot)
