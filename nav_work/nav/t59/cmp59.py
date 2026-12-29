"""t59/cmp59.py: T47 vs NEW (V1w+W1+W2b) tables per set -> res/cmp59.md. Counts from res/sets/wrong_SET_DET*.txt (drawset59: scored frames
as post51, spill split by minor58 into major / minor), rows from res/sets/eval53_SET_DET*.md (post59 = post53 scorer), newly missed segments
from res/sets/missed_SET_NEW.txt, ms/frame from the chunk pkls. Adoption check per set (confirm, no tuning): NEW false 0 and NEW major spill
<= T47 major spill; worse found / IoU reported."""
import os, re, ast, glob, pickle, json, sys
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t59'; RS = f'{D}/res/sets'
KEYS = [('1. 0 false movers', 'false-free windows'), ('1c. 0 leak blobs', 'leak-free frames'), ('2. every visible moving segment found', 'segments found'),
        ('4. at most 2 frames missed', 'end <= 2 missed'), ('5. 0 misses on middle frames', 'no middle miss')]
def rows(p):
    out = {}
    if not os.path.exists(p): return out
    t = open(p).read()
    for k, nm in KEYS:
        m = re.search(re.escape(k) + r'[^|]*\| ([^|]+) \| ([^|]+) \|', t)
        if m: out[nm] = f'{m.group(1).strip()} ({m.group(2).strip()})'
    m = re.search(r'outline IoU vs seg44 mask, frames hit[^|]*\| ([0-9.na]+) /', t)
    if m: out['IoU'] = m.group(1)
    m = re.search(r'frames hit / all visible-moving frames[^|]*\| (\d+)/(\d+)', t)
    if m: out['frames hit'] = f'{m.group(1)}/{m.group(2)}'
    return out
def cnt(p):
    if not os.path.exists(p): return {}
    l = open(p).readline(); return ast.literal_eval(l.split('counts', 1)[1].strip()) if 'counts' in l else {}
def ms(name, det):
    v = [pickle.load(open(f, 'rb')) for f in glob.glob(f'{D}/out/sets/{name}/{det}/*.pkl')]
    if not v: return '-'
    w = sum(c['b'] - c['a'] + 1 for c in v); return f"{sum(c['ms'] * (c['b'] - c['a'] + 1) for c in v) / w:.0f} ({w} fr)"
def missed(name):
    p = f'{RS}/missed_{name}_NEW.txt'
    if not os.path.exists(p): return '-'
    m = re.search(r': (\d+) segments newly missed vs T47 \(of (\d+) moving segments; found by NEW but missed by T47: (\d+)\)', open(p).readline())
    return f'{m.group(1)} (reverse {m.group(3)}, of {m.group(2)})' if m else '-'
SETS = json.load(open(f'{D}/res/sets59.json'))   # [[set name, chunk dir name, nd(0/1), label], ...] written by q59.sh
out = ['# T59: T47 (old reference) vs NEW = V1w+W1+W2b (T58), confirmation on unseen data, no tuning', '',
       'false = scored frames with a false object; spill = frames with spill blobs (major / minor by minor58); found = truth moving segments found '
       '(post51 bar row 2); IoU = outline IoU median on hit frames; newly missed = moving segments T47 found and NEW missed entirely', '',
       '| set | false T47 / NEW | spill major T47 / NEW | spill minor T47 / NEW | segments found T47 / NEW | frames hit T47 / NEW | IoU T47 / NEW | newly missed by NEW | ms/frame T47 / NEW | check |',
       '|---|---|---|---|---|---|---|---|---|---|']
verdict = []
for name, cdir, nd, label in SETS:
    sfx = '_nd' if nd else ''; mdx = '_nd_nd0' if nd else ''
    C = {d: cnt(f'{RS}/wrong_{name}_{d}{sfx}.txt') for d in ('T47', 'NEW')}; R = {d: rows(f'{RS}/eval53_{name}_{d}{mdx}.md') for d in ('T47', 'NEW')}
    g = lambda d, k: C[d].get(k, '-')
    ok = []
    if g('NEW', 'false') not in ('-', 0): ok.append(f"false {g('NEW', 'false')}")
    if g('NEW', 'spill_major') != '-' and g('T47', 'spill_major') != '-' and g('NEW', 'spill_major') > g('T47', 'spill_major'): ok.append('major spill > T47')
    chk = 'PASS' if not ok else 'WORSE: ' + ', '.join(ok)
    if not nd or name.startswith('simall') or name == 'fresh59': verdict.append(f'{label}: {chk}')
    out.append(f"| {label} | {g('T47', 'false')} / {g('NEW', 'false')} | {g('T47', 'spill_major')} / {g('NEW', 'spill_major')} | {g('T47', 'spill_minor')} / {g('NEW', 'spill_minor')} | "
               f"{R['T47'].get('segments found', '-')} / {R['NEW'].get('segments found', '-')} | {R['T47'].get('frames hit', '-')} / {R['NEW'].get('frames hit', '-')} | "
               f"{R['T47'].get('IoU', '-')} / {R['NEW'].get('IoU', '-')} | {missed(name) if not nd or name == 'fresh59' else '-'} | {ms(cdir, 'T47')} / {ms(cdir, 'NEW')} | {chk} |")
out += ['', '## adoption check (NEW: 0 false and major spill <= T47 on every set)', ''] + [f'- {v}' for v in verdict]
open(f'{D}/res/cmp59.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
