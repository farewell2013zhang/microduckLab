"""t7r/time_sum.py JSONL: per-2-frame mean CPU ms of the FU tracker parts from the rows' T dicts (epi Rust, h vcore tracker,
e EQ (Python + cv2 LK), fix gate, fu, net pre/post CPU (Python); net forward pass separately)."""
import sys, json, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]
keys = ['epi', 'h', 'e', 'fix', 'fu', 'netpre', 'netpost', 'netall']
n = len(R); per2 = {k: 2 * sum(r['T'].get(k, 0) for r in R) / n for k in keys}
core = per2['epi'] + per2['h'] + per2['e'] + per2['fix'] + per2['fu']
print('frames', n, 'per 2 frames mean ms:', {k: round(v, 2) for k, v in per2.items()})
print('tracker without net (epi+h+e+fix+fu) %.1f ms; + net pre/post CPU %.1f ms; robot est x2.5-3: %.0f-%.0f ms' % (core, core + per2['netpre'] + per2['netpost'], 2.5 * (core + per2['netpre'] + per2['netpost']), 3 * (core + per2['netpre'] + per2['netpost'])))
ep = [r['T']['epi'] for r in R if 'epi' in r['T']]; print('epi per net frame p50 %.2f p90 %.2f' % (np.median(ep), np.percentile(ep, 90)))
