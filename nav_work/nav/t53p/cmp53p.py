"""t53p/cmp53p.py: T47 | T53n | T53p tables for tune, seen s233, clean54 (overall, normal s270-272, STILL s275, PEER s276) -> res/cmp_T53p.md.
T47 / T53n columns are the existing results (t53/e47r, t53c/res, t53d/res/sets; read-only); T53p from t53p/res/sets."""
import sys, os, re, glob, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t53p'
import types; CS = types.SimpleNamespace(); _src = open(f'{D}/cmpset.py').read(); _ns = dict(re=re, os=os, glob=glob, pickle=pickle)
exec(_src[_src.index('KEYS = '):_src.index('COL = {}')], _ns); CS.rows, CS.counts, CS.runtime = _ns['rows'], _ns['counts'], _ns['runtime']   # helpers of cmpset.py
def col(md, wrong, tf, cdir): return (md, wrong, tf, cdir)
T = lambda s: True
SETS = [('tune (s217 s218)', 'tune', dict(T47=col(f'{N}/t53/e47r/eval47r_tune.md', f'{N}/t53c/res/wrong_e47_count.txt', lambda s: s in ('s217', 's218'), None))),
        ('seen s233', 'seen233', dict(T47=col(f'{N}/t53/e47r/eval47r_held.md', f'{N}/t53c/res/wrong_e47_count.txt', lambda s: s == 's233', None))),
        ('clean54 overall (s270 s271 s272 s275 s276)', 'clean54', {}), ('clean54 normal (s270 s271 s272)', 'clean54n', {}),
        ('clean54 STILL (s275)', 'clean54s', {}), ('clean54 PEER (s276)', 'clean54p', {})]
L = ['# T53p vs T47 / T53n (design 055 §99). false > spill > miss. seen s233 and clean54 used once, frozen.', '']
KS = ['false-free windows', 'leak-free frames', 'spill events / blob-frames', 'segments found', 'end <= 2 missed', 'no middle miss', 'IoU median']
for title, nm, extra in SETS:
    C = dict(extra)
    if 'T47' not in C: C['T47'] = col(f'{N}/t53d/res/sets/eval53_{nm}_T47.md', f'{N}/t53d/res/sets/wrong_{nm}_T47.txt', T, f'{N}/t53d/out/sets/{nm}/T47')
    C['T53n'] = col(f'{N}/t53d/res/sets/eval53_{nm}_T53n.md', f'{N}/t53d/res/sets/wrong_{nm}_T53n.txt', T, f'{N}/t53d/out/sets/{nm}/T53n')
    C['T53p'] = col(f'{D}/res/sets/eval53_{nm}_T53p.md', f'{D}/res/sets/wrong_{nm}_T53p.txt', T, f'{D}/out/sets/{nm}/T53p')
    C = {k: C[k] for k in ('T47', 'T53n', 'T53p')}
    R = {k: CS.rows(v[0]) for k, v in C.items()}; Q = {k: CS.counts(v[1], v[2]) for k, v in C.items()}
    L += [f'## {title}', '', '| metric | T47 | T53n | T53p |', '|---|---|---|---|']
    for k in KS: L.append(f'| {k} | ' + ' | '.join(R[x].get(k, '-') for x in C) + ' |')
    for kk in ('false', 'spill', 'miss'): L.append(f'| scored frames with {kk} | ' + ' | '.join(str(Q[x].get(kk, 0)) for x in C) + ' |')
    L.append('| ms/frame (chunk min-max) | ' + ' | '.join(CS.runtime(v[3]) if v[3] and os.path.isdir(v[3]) else '-' for v in C.values()) + ' |'); L.append('')
open(f'{D}/res/cmp_T53p.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
