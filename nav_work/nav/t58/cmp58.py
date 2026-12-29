"""t58/cmp58.py DET [DET ...]: full-eval table per set (tune, seen233, clean54, clean54n/s/p) for T47 | T53n | V1w | candidates, on the FIXED
truth and the OLD truth (t53/seg) -> res/cmp58.md. Counts from res/sets/wrong_SET_DET[ _old].txt (drawset, scored frames as post51; spill split by
minor58 into major / minor), rows from res/sets/eval53_SET_DET[_old].md (post51 scorer)."""
import sys, os, ast, types
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t58'
CS = types.SimpleNamespace(**(lambda g: (exec(open(f'{D}/cmpset.py').read().split('COL = {}')[0].replace('name, dets = sys.argv[1], sys.argv[2:]', ''), g), g)[1])({'__name__': 'cs58'}))
dets = sys.argv[1:]; SETS = ['tune', 'seen233', 'clean54', 'clean54n', 'clean54s', 'clean54p']
def cnt(p):
    if not os.path.exists(p): return {}
    l = open(p).readline(); return ast.literal_eval(l.split('counts', 1)[1].strip()) if 'counts' in l else {}
out = ['# T58 full eval: ' + ' | '.join(dets), '', 'spill frames = major / minor (minor58: thin band <= 6 px along the outline, mover-side colour dE <= DEMAX); '
       'newly missed = moving segments found by V1w but not by the candidate (res/sets/missed_SET_DET.txt)', '']
for suf, tn in (('', 'FIXED truth (t58/seg_fix)'), ('_old', 'OLD truth (t53/seg)')):
    out += [f'# {tn}', '']
    for s in SETS:
        C = {d: cnt(f'{D}/res/sets/wrong_{s}_{d}{suf}.txt') for d in dets}; R = {d: CS.rows(f'{D}/res/sets/eval53_{s}_{d}{suf}.md') for d in dets}
        out += [f'## {s}', '', '| metric | ' + ' | '.join(dets) + ' |', '|---|' + '---|' * len(dets)]
        out.append('| scored frames with false | ' + ' | '.join(str(C[d].get('false', '-')) for d in dets) + ' |')
        out.append('| spill frames major / minor (total) | ' + ' | '.join(f"{C[d].get('spill_major', '-')} / {C[d].get('spill_minor', '-')} ({C[d].get('spill', '-')})" for d in dets) + ' |')
        out.append('| scored frames with miss | ' + ' | '.join(str(C[d].get('miss', '-')) for d in dets) + ' |')
        for k in ['segments found', 'IoU median', 'spill events / blob-frames', 'false-free windows', 'leak-free frames', 'end <= 2 missed', 'no middle miss']:
            out.append(f'| {k} | ' + ' | '.join(R[d].get(k, '-') for d in dets) + ' |')
        if not suf:
            nm = []
            for d in dets:
                p = f'{D}/res/sets/missed_{s}_{d}.txt'; nm.append(open(p).readline().split(':')[1].split('segments')[0].strip() if os.path.exists(p) else '-')
            out.append('| newly missed segments vs V1w | ' + ' | '.join(nm) + ' |')
        out.append('')
open(f'{D}/res/cmp58.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
