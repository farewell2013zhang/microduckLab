"""t28/tml28.py SEEDS: per arm (t28b, t28v) online sidecar timing (tr_ms = trust pre+post, rs_ms = tracker+app+trust; mean / p95 over all
rows) and chain-force lock births (rows whose trust info ends with 'chain'), summed over the seeds."""
import sys, json, numpy as np
RD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28/runs'
S = [int(x) for x in sys.argv[1].split(',')]
for arm in ('t28b', 't28v'):
    tr, rs, nch, nrow = [], [], 0, 0
    for s in S:
        try: R = [json.loads(l) for l in open(f'{RD}/{arm}_l_s{s}.live.jsonl')]
        except FileNotFoundError: continue
        nrow += len(R)
        for r in R:
            if r.get('tr_ms') is not None: tr.append(r['tr_ms'])
            if r.get('rs_ms') is not None: rs.append(r['rs_ms'])
            t = r.get('tr')
            if isinstance(t, list) and len(t) > 3 and t[3] == 'chain': nch += 1
    tr, rs = np.array(tr), np.array(rs)
    print(f'{arm}: rows {nrow} tr_ms mean {tr.mean():.2f} p95 {np.percentile(tr, 95):.2f} | rs_ms mean {rs.mean():.2f} p95 {np.percentile(rs, 95):.2f} | chain-force births {nch}')
