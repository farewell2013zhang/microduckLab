"""t53d/cmpset.py NAME DET [DET ...]: side-by-side table (T51 post51 scorer rows + wrong-frame counts + runtime) -> res/sets/cmp_NAME.md.
For NAME tune / seen233 the existing T47 / T51 / T53 results on the same inputs (t53/e47r, t53/e51, t53c) are added as reference columns."""
import sys, re, os, glob, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t53d'
name, dets = sys.argv[1], sys.argv[2:]
KEYS = [('1. 0 false movers', 'false-free windows'), ('1c. 0 leak blobs', 'leak-free frames'), ('2. every visible moving segment found', 'segments found'),
        ('4. at most 2 frames missed', 'end <= 2 missed'), ('5. 0 misses on middle frames', 'no middle miss')]
def rows(p):
    out = {}
    if not os.path.exists(p): return out
    t = open(p).read()
    for k, nm in KEYS:
        m = re.search(re.escape(k) + r'[^|]*\| ([^|]+) \| ([^|]+) \|', t)
        if m: out[nm] = f'{m.group(1).strip()} ({m.group(2).strip()})'
    m = re.search(r'leak blobs[^|]*: frames with blobs (\d+)/(\d+) evaluated frames, (\d+) events, (\d+) blob-frames', t)
    if m: out['spill events / blob-frames'] = f'{m.group(3)} / {m.group(4)}'
    m = re.search(r'outline IoU vs seg44 mask, frames hit[^|]*\| ([0-9.]+) /', t)
    if m: out['IoU median'] = m.group(1)
    return out
def counts(p, tagf):
    c = {}
    if not os.path.exists(p): return c
    for l in open(p):
        if l.startswith('#'): continue
        tg = re.search(r'(s\d\d\d)', l)
        if not tg or not tagf(tg.group(1)): continue
        for k in set(re.findall(r'false|spill|miss', l.split(' blobs')[0].lower())): c[k] = c.get(k, 0) + 1
    return c
def runtime(cdir):
    v = [(pickle.load(open(f, 'rb'))['ms'], 0) for f in glob.glob(f'{cdir}/*.pkl')]
    return f'{min(x for x, _ in v):.0f}-{max(x for x, _ in v):.0f}' if v else '-'
COL = {}
ref = dict(tune=('tune', lambda s: s in ('s217', 's218')), seen233=('held', lambda s: s == 's233')).get(name)
if ref:
    st, tf = ref
    COL['T47'] = (f'{N}/t53/e47r/eval47r_{st}.md', f'{N}/t53c/res/wrong_e47_count.txt', tf, f'{N}/t53/e47/out/eval47')
    COL['T51'] = (f'{N}/t53/e51/res/eval51_{st}.md', f'{N}/t53c/res/wrong_e51_count.txt', tf, None)
    COL['T53'] = (f'{N}/t53c/res/eval53_{st}.md', f'{N}/t53c/res/wrong_e53.txt', tf, None)
for d in dets: COL[d] = (f'{D}/res/sets/eval53_{name}_{d}.md', f'{D}/res/sets/wrong_{name}_{d}.txt', lambda s: True, f'{D}/out/sets/{name}/{d}')
if os.environ.get('CMPN'):   # T47 | T53 | T53b | T53n columns, output cmp_NAME_n.md
    COL.pop('T51', None); COL = {k: COL[k] for k in ['T47', 'T53', 'T53b', 'T53n'] if k in COL}; name_out = name + '_n'
else: name_out = name
L = [f'# {name}: ' + ' | '.join(COL), '', '| metric | ' + ' | '.join(COL) + ' |', '|---|' + '---|' * len(COL)]
R = {k: rows(v[0]) for k, v in COL.items()}; C = {k: counts(v[1], v[2]) for k, v in COL.items()}
for k in ['false-free windows', 'leak-free frames', 'spill events / blob-frames', 'segments found', 'end <= 2 missed', 'no middle miss', 'IoU median']:
    L.append(f'| {k} | ' + ' | '.join(R[x].get(k, '-') for x in COL) + ' |')
for kk in ('false', 'spill', 'miss'): L.append(f'| scored frames with {kk} | ' + ' | '.join(str(C[x].get(kk, 0)) for x in COL) + ' |')
L.append('| ms/frame (chunk min-max) | ' + ' | '.join(runtime(v[3]) if v[3] and name not in ('tune', 'seen233') or (v[3] and v[3].startswith(D)) else '-' for v in COL.values()) + ' |')
os.makedirs(f'{D}/res/sets', exist_ok=True); open(f'{D}/res/sets/cmp_{name_out}.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
