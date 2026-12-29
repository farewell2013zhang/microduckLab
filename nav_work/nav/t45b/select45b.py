"""t45/select45.py NAME1 NAME2 ...: pick the setting on TUNING seeds (s217+s218) by the rule written in HANDOFF.md before the final run:
candidate/look (COMB, window G5 or G10): max synT ok subject to synT still <= 5 %, wrong cannot-tell 'move' <= 3 %, still points 'move'
<= 3 % (and <= 3 % in the < 0.6 m bin); if none qualifies: min (excess of the three 'move' limits + synT still excess), then max synT ok.
Full-frame: reported for the same setting. Writes res/chosen.txt: 'NAME W P_SET'."""
import sys, os, json
sys.argv = [sys.argv[0]] + sys.argv[1:]
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45b')
import sum45b as S
names = sys.argv[1:]; rows = []
for nm in names:
    S.SFX = '.' + nm; R = [r for r in S.load() if r['tag'] in S.GROUPS['tuning']]
    if not R: continue
    for W in ('G5', 'G10'):
        pc = lambda xs, v: 100 * sum(r['comb'][W] == v for r in xs) / max(len(xs), 1)
        T_ = [r for r in R if r['cls'] == 'synT']; Fu = [r for r in R if r['cls'] == 'fixFunk']; S_ = [r for r in R if r['cls'] == 'synS']
        Sn = [r for r in S_ if r['depth'] is not None and r['depth'] < 0.6]
        d = S.dstats(R, 'D' + W[1:])
        v = dict(nm=nm, W=W, ok=pc(T_, 'ok'), still=pc(T_, 'rej'), wm=pc(Fu, 'ok'), sm=pc(S_, 'ok'), nm6=pc(Sn, 'ok'), rec=d['rec'], fpw=d['fpw'])
        v['exc'] = max(0, v['wm'] - 3) + max(0, v['sm'] - 3) + max(0, v['nm6'] - 3) + max(0, v['still'] - 5)
        rows.append(v); print(' '.join(f'{k} {x:.1f}' if isinstance(x, float) else f'{k} {x}' for k, x in v.items()))
best = sorted(rows, key=lambda v: (v['exc'] > 0, v['exc'], -v['ok']))[0]
ps = dict(l.split(None, 1) for l in open(f'{N}/t45b/variants.txt').read().strip().splitlines())[best['nm']]
open(f'{N}/t45b/res/chosen.txt', 'w').write(f"{best['nm']} {best['W']} {ps}\n")
print('CHOSEN', best)
