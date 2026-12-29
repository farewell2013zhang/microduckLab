"""t11/table_11.py: copy of t9/table_9.py on t12b/runs + predc = carried-lock prediction-correct % (T11 metric fix; pred = old).
t9/table_9.py ARMS SEEDS (comma lists): design 055 T9 = t8/table_8.py on t9/runs + slide share (share of visible-wrong frames in
"slide" segments, t9/why_12b_live.json) and pooled visible-wrong per arm. Original: t8/table_8.py: design 055 T8 summary per run and per arm from t8/runs (run logs, TRUTH=v scores, live rows, nogo_score).
Columns: nav (coverage, penalised collisions, falls, in view %, locked %, dist in 0.8-5 m %, min drop, retreats / in view in
retreat %, nogo body/footprint entries), tracking (kept-visible %, visible-wrong %, prediction correct %, to_wrong, bad %),
follow (obs on target %, latency render->used p50/p95), timing (sidecar ms per 2 frames incl. net, p50/p95; render->output)."""
import json, re, os, sys, glob, subprocess
import numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; RD = f'{N}/t12b/runs'; PY = sys.executable
ARMS = sys.argv[1].split(','); SEEDS = [int(x) for x in sys.argv[2].split(',')]
WHY = json.load(open(f'{N}/t12b/why_12b_live.json')) if os.path.exists(f'{N}/t12b/why_12b_live.json') else {}


def num(p, s, k=1, f=float):
    m = re.search(p, s)
    return f(m.group(k)) if m else None


rows = {}
for arm in ARMS:
    for s in SEEDS:
        tag = f'{arm}_l_s{s}'; lg = f'{RD}/log_{tag}.txt'
        if not os.path.exists(lg) or not os.path.exists(f'{RD}/{tag}.jsonl'): continue
        L = open(lg).read(); r = {'tag': tag}
        r['cov'] = num(r'coverage of reachable floor ([\d.]+)%', L)
        r['pen'] = num(r'penalised collision events (\d+) \(open', L, f=int)
        r['inview'] = num(r'\n  in view ([\d.]+)%  locked', L); r['locked'] = num(r'locked ([\d.]+)%  losses', L)
        r['d0825'] = num(r'within 0.8-5 m ([\d.]+)%', L)
        r['node_err'] = num(r'node error after fit mean ([\d.]+)', L)
        r['vetoes'] = num(r'vetoes \(1 m / 1 min\) (\d+)', L, f=int); r['false_relock'] = num(r'FALSE RE-LOCKS inside a ban (\d+)', L, f=int)
        m = re.search(r'\| ' + tag + r' \| (\d+) \| [^|]* \| (\d+) \| ([\d.]+) \| ([\d.na]+) \| (\d+) \| ([\d.]+) / ([\d.]+)', L)
        if m: r.update(falls=int(m.group(1)), retreats=int(m.group(2)), retr_s=float(m.group(3)), retr_inview=float(m.group(4)), mindrop=float(m.group(6)))
        ng = subprocess.run([PY, f'{N}/t6z/nogo_score.py', f'{N}/t6z/zones_a.json', f'{RD}/{tag}.jsonl', '--tsv'], capture_output=True, text=True).stdout.strip().split('\n')
        if len(ng) > 1:
            v = ng[1].split('\t'); r['ng_body'] = int(v[1]); r['ng_foot'] = int(v[3]); r['ng_mind'] = float(v[5])
        sc = f'{RD}/{tag}.score_live_v_h.json'
        if os.path.exists(sc):
            S = json.load(open(sc)); h = S['h']
            r.update(kept=h['kept_vis_pct'], viswrong=100 * h['vis_wrong_share'], pred=100 * h['pred_correct_share'], predc=100 * h['pred_carried_share'] if 'pred_carried_share' in h else None, pcn=h.get('pred_carried_n', 0), pcok=round(h.get('pred_carried_share', 0) * h.get('pred_carried_n', 0)), app_ms=None, to_wrong=h['to_wrong'], bad=100 * h['bad_share'], vis_s=S['vis_s'])
        an = f'{RD}/anal_{tag}.log'
        if os.path.exists(an):
            A = open(an).read()
            r['on_target'] = num(r'on target \d+ \(([\d.]+)%\)', A)
            m = re.search(r'render -> follow uses it: p5/50/95 \[ *([\d.]+) +([\d.]+) +([\d.]+)\]', A)
            if m: r['lat50'], r['lat95'] = float(m.group(2)), float(m.group(3))
            r['wrong_eps'] = num(r'wrong episodes (\d+)', A, f=int)
        lv = f'{RD}/{tag}.live.jsonl'
        if os.path.exists(lv):
            X = [json.loads(l) for l in open(lv)]
            pair = [a['rs_ms'] + b['rs_ms'] + a['net_ms'] + b['net_ms'] for a, b in zip(X[::2], X[1::2])]
            r['t2_50'], r['t2_95'] = np.percentile(pair, [50, 95]); r['out50'], r['out95'] = np.percentile([x['out_ms'] for x in X], [50, 95])
            ap = [x.get('app_ms') or 0 for x in X if x.get('net')]
            r['app_ms'] = float(np.mean(ap)) if ap else None
            r['skip'] = 100 * sum(x['skipped'] for x in X) / max(len(X) + sum(x['skipped'] for x in X), 1)
        if tag in WHY:
            W = WHY[tag]; vw = W['base']['vw']; r['tv_n'] = W['base']['tv']; r['vw_n'] = vw
            r['slide_vw'] = sum(x['nvw'] for x in W['segs'] if x['ty'] == 'slide'); r['slide'] = 100 * r['slide_vw'] / vw if vw else None
        rows[tag] = r

K = ['cov', 'pen', 'falls', 'mindrop', 'inview', 'locked', 'd0825', 'retreats', 'retr_inview', 'ng_body', 'ng_foot', 'ng_mind', 'node_err', 'vetoes', 'false_relock',
     'kept', 'viswrong', 'pred', 'predc', 'to_wrong', 'bad', 'on_target', 'wrong_eps', 'lat50', 'lat95', 't2_50', 't2_95', 'out50', 'out95', 'skip', 'app_ms', 'slide']
f = lambda x: '-' if x is None else (f'{x:.1f}' if isinstance(x, float) else str(x))
print('| run | ' + ' | '.join(K) + ' |'); print('|' + '---|' * (len(K) + 1))
for t, r in rows.items(): print(f'| {t} | ' + ' | '.join(f(r.get(k)) for k in K) + ' |')
print('\nper arm: mean over seeds (sum for pen/falls/ng_*/to_wrong/wrong_eps/false_relock)')
SUM = {'pen', 'falls', 'ng_body', 'ng_foot', 'to_wrong', 'wrong_eps', 'false_relock', 'retreats'}
for arm in ARMS:
    R = [r for t, r in rows.items() if t.startswith(arm + '_')]
    out = []
    for k in K:
        v = [r[k] for r in R if r.get(k) is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
        out.append('-' if not v else (str(int(sum(v))) if k in SUM else (f'{min(v):.2f}' if k in ('mindrop', 'ng_mind') else f'{np.mean(v):.1f}')))
    print(f'| {arm} (n={len(R)}) | ' + ' | '.join(out) + ' |')
    tv = sum(r.get('tv_n', 0) for r in R); vw = sum(r.get('vw_n', 0) for r in R); sl = sum(r.get('slide_vw', 0) for r in R)
    pcn = sum(r.get('pcn', 0) for r in R); pck = sum(r.get('pcok', 0) for r in R)
    print(f'    pooled carried-lock prediction-correct {100*pck/max(pcn,1):.1f}% ({pck}/{pcn})')
    print(f'    pooled: tracked-visible {tv} frames, visible-wrong {vw} = {100*vw/max(tv,1):.1f}%, slide {sl} = {100*sl/max(vw,1):.1f}% of visible-wrong')
print(f'\npaired differences (arm - {ARMS[0]}) per seed for key metrics')
for arm in ARMS[1:]:
    for k in ['cov', 'inview', 'locked', 'retr_inview', 'kept', 'viswrong', 'mindrop', 'ng_body', 'ng_foot']:
        d = [rows[f'{arm}_l_s{s}'].get(k) - rows[f'{ARMS[0]}_l_s{s}'].get(k) for s in SEEDS if f'{arm}_l_s{s}' in rows and f'{ARMS[0]}_l_s{s}' in rows
             and rows[f'{arm}_l_s{s}'].get(k) is not None and rows[f'{ARMS[0]}_l_s{s}'].get(k) is not None]
        d = [x for x in d if not np.isnan(x)]
        if d: print(f'{arm} {k}: ' + ' '.join(f'{x:+.1f}' for x in d) + f'  mean {np.mean(d):+.1f}  better-in {sum(x > 0 for x in d)}/{len(d)}')
