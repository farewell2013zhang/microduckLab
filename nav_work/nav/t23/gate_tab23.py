"""t23/gate_tab23.py NAME START: T13e gate table (pick-rule part 1): twin held-out (10 recs, eval_pr23 recurrent for prior nets) and sim
AP (sim_eval23 recurrent) of NAME vs START (t13e/res, t13e/res_net for the plain start nets); tolerance 0.005."""
import sys, os, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e')
from eval_pr import ap
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
TAGS = 't11b_l_s57 t11b_l_s58 t11b_l_s59 t11b_l_s60 t11b_l_s61 t11b_l_s62 t9b_l_s46 t9b_l_s48 t9b_l_s50 t13b_l_s1009'.split()
pk = lambda *c: next(x for x in c if os.path.exists(x))
TOL = 0.005


def twin(n):
    R = [json.load(open(pk(f'{N}/t23/res/pr_{n}_{t}.json', f'{N}/t13e/res/pr_{n}_{t}.json'))) for t in TAGS]
    mv = [x for r in R for x in r['moving']]; al = [x for r in R for x in r['moving'] + r['still'] + r['none']]; stl = [x for r in R for x in r['still']]
    rec = np.array([x[1] for x in mv]); hp = sum(np.array(r['hp']) for r in R); hn = sum(np.array(r['hn']) for r in R)
    return dict(ap=ap(hp, hn)[0], rec=rec.mean(), det=100 * (rec >= 0.1).mean(), prec=np.mean([x[2] for x in mv if x[2] is not None]),
                fb=np.mean([x[4] for x in al]), still=100 * np.mean([(x[1] or 0) >= 0.1 for x in stl]))


def sim(n):
    return json.load(open(pk(f'{N}/t23/res_net/sim_{n}.json', f'{N}/t13e/res_net/sim_{n}.json')))


name, start = sys.argv[1], sys.argv[2]
print('net | twin AP | mov rec | det% | prec | false blobs/f | still det% | seq | held | real | photo_old | photo_gen')
ok = True; rows = {}
for n in (start, name):
    t = twin(n); s = sim(n); rows[n] = (t, s)
    print(f"{n} | {t['ap']:.3f} | {t['rec']:.3f} | {t['det']:.1f} | {t['prec']:.3f} | {t['fb']:.2f} | {t['still']:.1f} | " + ' | '.join(f"{s[k]['ap']:.3f}" for k in ('seq', 'held', 'real', 'photo_old', 'photo_gen')))
(t0, s0), (t1, s1) = rows[start], rows[name]
fails = []
if t1['ap'] < t0['ap'] - TOL: fails.append(f"twin AP {t1['ap']:.3f} < {t0['ap']:.3f}-{TOL}")
for k in ('seq', 'held', 'real', 'photo_old', 'photo_gen'):
    if s1[k]['ap'] < s0[k]['ap'] - TOL: fails.append(f"{k} {s1[k]['ap']:.3f} < {s0[k]['ap']:.3f}-{TOL}")
print(f"GATE {name} vs {start}: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
print('sim bg FP % (all / no light):', {n: {k: (rows[n][1][k]['bg_fp_pct'], rows[n][1][k]['bg_fp_nolight_pct']) for k in ('seq', 'held', 'real', 'photo_old', 'photo_gen')} for n in rows})
