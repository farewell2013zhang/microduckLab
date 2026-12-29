"""t53c/cmp53.py: T47 / T51 / T53 side by side on the t53 inputs (bar rows from the post md files; false / spill / miss frame
counts from drawall53 on identical scored frames) -> res/cmp53.md"""
import re, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t53c'
MD = dict(T47={s: f'{N}/t53/e47r/eval47r_{s}.md' for s in ('tune', 'held')}, T51={s: f'{N}/t53/e51/res/eval51_{s}.md' for s in ('tune', 'held')},
          T53={s: f'{D}/res/eval53_{s}.md' for s in ('tune', 'held')})
CNT = dict(T47=f'{D}/res/wrong_e47_count.txt', T51=f'{D}/res/wrong_e51_count.txt', T53=f'{D}/res/wrong_e53.txt')
KEYS = [('1. 0 false movers', 'false-free windows'), ('1c. 0 leak blobs', 'leak-free frames'), ('2. every visible moving segment found', 'segments found'),
        ('4. at most 2 frames missed', 'end <= 2 missed'), ('5. 0 misses on middle frames', 'no middle miss')]
def rows(p):
    out = {}
    if not os.path.exists(p): return out
    t = open(p).read()
    for k, name in KEYS:
        m = re.search(re.escape(k) + r'[^|]*\| ([^|]+) \| ([^|]+) \|', t)
        if m: out[name] = f'{m.group(1).strip()} ({m.group(2).strip()})'
    m = re.search(r'leak blobs[^|]*: frames with blobs (\d+)/(\d+) evaluated frames, (\d+) events, (\d+) blob-frames', t)
    if m: out['spill events / blob-frames'] = f'{m.group(3)} / {m.group(4)}'
    m = re.search(r'outline IoU vs seg44 mask, frames hit[^|]*\| ([0-9.]+) /', t)
    if m: out['IoU median'] = m.group(1)
    return out
def counts(p):
    c = {}
    if not os.path.exists(p): return c
    for l in open(p):
        tag = re.search(r'(s2\d\d)', l); kinds = re.findall(r'false|spill|miss', l.split(' blobs')[0].lower())
        if not tag: continue
        st = 'held' if tag.group(1) == 's233' else 'tune'
        for k in set(kinds): c[(st, k)] = c.get((st, k), 0) + 1
    return c
L = ['# T53 vs T47 vs T51 on t53 inputs (t53/runs + t53/seg, scorer = T51 post51 rules)', '']
for st in ('tune', 'held'):
    L += [f'## {st}', '', '| metric | T47 | T51 | T53 |', '|---|---|---|---|']
    R = {k: rows(MD[k][st]) for k in MD}; C = {k: counts(CNT[k]) for k in CNT}
    for k in ['false-free windows', 'leak-free frames', 'spill events / blob-frames', 'segments found', 'end <= 2 missed', 'no middle miss', 'IoU median']:
        L.append(f'| {k} | ' + ' | '.join(R[x].get(k, '-') for x in ('T47', 'T51', 'T53')) + ' |')
    for kk in ('false', 'spill', 'miss'):
        L.append(f'| scored frames with {kk} | ' + ' | '.join(str(C[x].get((st, kk), 0)) for x in ('T47', 'T51', 'T53')) + ' |')
    L.append('')
open(f'{D}/res/cmp53.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
