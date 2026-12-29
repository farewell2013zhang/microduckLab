"""t61b/f5main.py JSON COMBODIR SET: classify every false region of a dsc61b JSON (fobj) with the T61b light test (vs r-2, ring-registered):
'shadow-like' = explained as a darkening light change of the same surface (F5 candidates: shadow-map edges), 'highlight-like' = brightening,
else 'other'. Main objects (id < 10000) and S3/S4 (>= 10000) separately. Prints JSON counts (frames) + examples."""
import sys, json, glob, pickle, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b')
import common61b as C, pf61b as P, numpy as np
js, cd, st = sys.argv[1:4]
D = json.load(open(js)); cnt = collections.defaultdict(set); ex = collections.defaultdict(list); clips = {}
def mask(tag, f, oid):
    for fn in sorted(glob.glob(f'{cd}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        if c['a'] <= f <= c['b']:
            for oi, p in c['frames'].get(f, []):
                if oi == oid: return C.up(p)
for tag, f, oid, f2 in D['fobj']:
    if tag not in clips: clips[tag] = C.clip_of(st, tag)
    clip = clips[tag]; m = mask(tag, f, oid)
    if m is None or f < 2: continue
    off, J, ri = P.rereg(clip, f, f - 2, m)
    ys, xs = np.nonzero(m); isl, li = P.light_test(clip, f, f - 2, xs.astype(np.float32), ys.astype(np.float32), off)
    k = ('main' if oid < 10000 else 'S3S4') + '_' + (('shadow-like' if li.get('gmed', 1) < 1 else 'highlight-like') if isl else 'other')
    cnt[k].add((tag, f)); ex[k].append((tag, f, oid))
print(json.dumps(dict(counts={k: len(v) for k, v in sorted(cnt.items())}, ex={k: v[:30] for k, v in ex.items()})))
