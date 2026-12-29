"""t57/cmp57.py CAND [CAND ...]: T47 | T53n | candidates on tune, seen233, clean54 (+ clean54n / clean54s / clean54p) -> res/cmp57.md.
Rows from the post51 scorer md files (t53/e47r + t53c wrong counts for T47 on tune/seen as t53d cmpset; t53d res/sets for T53n and clean54 T47)."""
import sys, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t57')
import types
CS = types.SimpleNamespace(**(lambda g: (exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t57/cmpset.py').read().split('COL = {}')[0].replace('name, dets = sys.argv[1], sys.argv[2:]', ''), g), g)[1])({'__name__': 'cs57'}))
N = CS.N; D = f'{N}/t57'; cands = sys.argv[1:]
SETS = [('tune', 'tune', lambda s: s in ('s217', 's218')), ('seen233', 'held', lambda s: s == 's233'), ('clean54', None, None),
        ('clean54n', None, None), ('clean54s', None, None), ('clean54p', None, None)]
out = ['# T57 full eval: T47 | T53n | ' + ' | '.join(cands), '']
for name, st, tf in SETS:
    COL = {}
    if st: COL['T47'] = (f'{N}/t53/e47r/eval47r_{st}.md', f'{N}/t53c/res/wrong_e47_count.txt', tf)
    else: COL['T47'] = (f'{N}/t53d/res/sets/eval53_{name}_T47.md', f'{N}/t53d/res/sets/wrong_{name}_T47.txt', lambda s: True)
    COL['T53n'] = (f'{N}/t53d/res/sets/eval53_{name}_T53n.md', f'{N}/t53d/res/sets/wrong_{name}_T53n.txt', lambda s: True)
    for c in cands: COL[c] = (f'{D}/res/sets/eval53_{name}_{c}.md', f'{D}/res/sets/wrong_{name}_{c}.txt', lambda s: True)
    R = {k: CS.rows(v[0]) for k, v in COL.items()}; C = {k: CS.counts(v[1], v[2]) for k, v in COL.items()}
    out += [f'## {name}', '', '| metric | ' + ' | '.join(COL) + ' |', '|---|' + '---|' * len(COL)]
    for kk in ('false', 'spill', 'miss'): out.append(f'| scored frames with {kk} | ' + ' | '.join(str(C[x].get(kk, 0)) for x in COL) + ' |')
    for k in ['false-free windows', 'leak-free frames', 'spill events / blob-frames', 'segments found', 'end <= 2 missed', 'no middle miss', 'IoU median']:
        out.append(f'| {k} | ' + ' | '.join(R[x].get(k, '-') for x in COL) + ' |')
    out.append('')
open(f'{D}/res/cmp57.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
