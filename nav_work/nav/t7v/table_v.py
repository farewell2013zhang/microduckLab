"""t7v/table_v.py: old vs T7v truth, twin moving recall (mean), bg FP, AP and recall at pooled bg FP 0.5 / 1 %."""
import json, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; TAGS = ('t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9')
for n in ('Be7f', 'Be7t2', 'Be7t3'):
    for v in ('', '_v'):
        d = 't7f' if (n == 'Be7f' and v == '') else 't7t'
        try:
            tw = [json.load(open(f'{N}/{d}/res_net/twin_{n}_{t}{v}.json'))['base/moving'] for t in TAGS]
            ro = json.load(open(f'{N}/t7t/res_net/roc_{n}{v}.json'))
        except FileNotFoundError: continue
        f = lambda k, s=100: '/'.join(f'{s*x[k]:.1f}' if s != 1 else str(x[k]) for x in tw)
        g = lambda k: '/'.join(f'{100*ro[t][k]:.1f}' for t in TAGS)
        print(f"{n:6s} {'new' if v else 'old'} n {f('n',1)} rec {f('recall_mean')} bgFP {f('bg_fp_pct',1)} AP {g('ap')} r@0.5% {g('rec@fp0.5%')} r@1% {g('rec@fp1%')}")
