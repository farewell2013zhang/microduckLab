"""t61e/novid/list_nomover.py: false frames of T61d variants whose whole image has no truth mover (truth npx < 10 half px)."""
import sys, json, glob, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t59', f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44'): sys.path.insert(0, p)
import sc59
import ref46 as M, truth59 as TR
TR.patch(M)
cl = {}; out = collections.defaultdict(list)
for fn in sorted(glob.glob(f'{N}/t61d/res/sets/dsc*_T61d_*.json')):
    if 'realnodev' in fn: continue
    d = json.load(open(fn)); v = fn.split('_T61d_')[1][:-5]; st = fn.split('/')[-1].split('_T61d_')[0]
    for e in d['fobj']:
        tag, f = e[0], e[1]
        if tag not in cl: cl[tag] = M.Clip(tag)
        npx = int(cl[tag].Z['npx'][f])
        out[v].append((st, tag, f, e[2], npx))
for v, L in out.items():
    no = [x for x in L if x[4] < 10]
    print(v, 'false frames', len(set((x[1], x[2]) for x in L)), 'no-mover', len(set((x[1], x[2]) for x in no)))
    for x in no: print('  ', x)
json.dump({v: [x for x in L if x[4] < 10] for v, L in out.items()}, open('nomover.json', 'w'))
