"""t7s/time_sum_s.py JSONL [JSONL...]: per-2-frame CPU ms of the h2 tracker parts (pairs of consecutive frames: the
net frame + the frame after) - mean, median, p95 per part; total = epi + h + fix + netpre + netpost (net forward excluded)."""
import sys, json, numpy as np
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(fn)]
    R = R[1:]  # first frame: init
    n2 = len(R) // 2
    parts = ['epi', 'h', 'fix', 'netpre', 'netpost', 'small']
    P = {k: np.array([sum(r['T'].get(k, 0) for r in R[2 * j:2 * j + 2]) for j in range(n2)]) for k in parts}
    P['total'] = P['epi'] + P['h'] + P['fix'] + P['netpre'] + P['netpost']
    if 'Tc' in R[0]:
        Q = {k: np.array([sum(r['Tc'].get(k, 0) for r in R[2 * j:2 * j + 2]) for j in range(n2)]) for k in ('epi', 'h', 'fix')}
        Q['epi+h+fix'] = Q['epi'] + Q['h'] + Q['fix']
        print('   CPU time (thread_time):', ' '.join('%s %.1f/%.1f/%.1f' % (k, v.mean(), np.median(v), np.percentile(v, 95)) for k, v in Q.items()))
    hs = [r['T']['hs'] for r in R if 'hs' in r['T']]
    out = ' '.join('%s %.1f/%.1f/%.1f' % (k, v.mean(), np.median(v), np.percentile(v, 95)) for k, v in P.items())
    print(fn.split('/')[-1], 'pairs', n2, '(mean/p50/p95 ms per 2 frames)', out)
    if hs:
        hs = np.array(hs); print('   h stages per frame mean (pre, camera, cands, target, refill):', np.round(hs.mean(0), 2))
