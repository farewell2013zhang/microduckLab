"""t67/anchors_near.py SCOREJSON INDIR TD: per animal visible-moving run, missed frames and confirmed (input) regions ON the animal (frames)."""
import sys, json, glob, pickle, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66'); import common61b as C, numpy as np, cv2
d = json.load(open(sys.argv[1])); IN, TD = sys.argv[2], sys.argv[3]
runs = collections.defaultdict(list)
for t, k, f, h in d['vmh']:
    r = runs[(t, k)]
    if r and f - r[-1][-1][0] <= 8: r[-1].append((f, h))
    else: r.append([(f, h)])
FR = {}
for (t, k), rs in sorted(runs.items()):
    if t not in FR:
        FR[t] = {}
        for fn in sorted(glob.glob(f'{IN}/{t}_*.pkl')):
            A = pickle.load(open(fn, 'rb'))
            for f, v in A['frames'].items(): FR[t][f] = v
    for r in rs:
        f0, f1 = r[0][0], r[-1][0]; on = []
        for f in range(f0 - 20, f1 + 21):
            if f not in FR[t] or not FR[t][f]: continue
            cl = cv2.imread(f'{TD}/truth/{t}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
            if cl is None: continue
            tm = cv2.resize((cl == 10 + k).astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
            if any((C.up(p) & tm).sum() >= 5 for oi, p in FR[t][f] if oi < 100000): on.append(f)
        print(t, 'a%d' % k, f'{f0}-{f1}', 'vm', len(r), 'hit', sum(h for _, h in r), 'confirmed-on-animal', (min(on), max(on), len(on)) if on else None)
