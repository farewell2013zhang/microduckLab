"""t29/tm29.py A.jsonl B.jsonl: E-core proxy timing (taskpolicy -b REPLAY t9b_l_s37) of trk_live29 rows: tr_ms (trust pre+post incl. ToF
projection / still test), tof_ms (live ToF row reading), sum; mean / p95 over all frames and over net frames."""
import sys, json, numpy as np
for p in sys.argv[1:]:
    R = [json.loads(l) for l in open(p)]
    for nm, sel in (('all', R), ('net', [r for r in R if r.get('net')])):
        tr = np.array([r['tr_ms'] for r in sel]); tf = np.array([r.get('tof_ms') or 0.0 for r in sel]); s = tr + tf
        print(f"{p.split('/')[-1]:14s} {nm:3s} n {len(sel):5d} | tr_ms mean {tr.mean():.2f} p95 {np.percentile(tr, 95):.2f} | tof_read mean {tf.mean():.2f} p95 {np.percentile(tf, 95):.2f} | sum mean {s.mean():.2f} p95 {np.percentile(s, 95):.2f}")
