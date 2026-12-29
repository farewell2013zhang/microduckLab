"""diag_lost.py JUDGE.jsonl A B: per object with judged frames in [A, B]: per-frame verdicts + object-level records (f < 0)"""
import json, sys
J = [json.loads(l) for l in open(sys.argv[1])]; a, b = int(sys.argv[2]), int(sys.argv[3])
i = 0
while i < len(J):
    j = J[i]; k = i
    grp = []
    while k < len(J) and J[k]['obj'] == j['obj'] and J[k]['src'] == j['src']:
        grp.append(J[k]); k += 1
        if J[k - 1]['f'] == -1: break
    fs = [g['f'] for g in grp if g['f'] >= 0]
    if fs and min(fs) <= b and max(fs) >= a:
        print('OBJ', j['obj'], j['src'], min(fs), max(fs))
        for g in grp:
            inf = g['info']; print('   ', g['f'], g['keep'], g['why'][:170], {q: inf[q] for q in ('n', 'chg', 'st_st', 'st_pres', 'st_pm', 'st_ps', 'st_rr', 'st_rm', 'st_rs', 'cb_rc', 'cb_bc') if q in inf})
    i = max(k, i + 1)
