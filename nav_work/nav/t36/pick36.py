"""t36/pick36.py: longest c3m3 (c3c) failure runs under fk: contiguous fk frames not on target (gaps <= 3 fr merged), with >= 15 frames
visible & moving inside the run. Prints top runs per recording -> res/pick36.json (best run per recording, sorted by length)."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t18'); sys.path.insert(0, f'{N}/t36')
import m17, fair36
out = []
for t in m17.RECS:
    z = np.load(f'{N}/t28/sc/frames_{t}_rp_c3c_v19.npz'); vis, on, trk = (z[k].astype(bool) for k in ('vis', 'on', 'trk')); n = len(vis)
    sp = np.load(f'{N}/t19/truth/{t}.truth19.npz')['speed'][:n]; _, fk, _, mov = fair36.masks(vis, sp)
    bad = np.nonzero(fk & ~on)[0]; runs = []
    if len(bad):
        s = p = bad[0]
        for i in list(bad[1:]) + [None]:
            if i is not None and i - p <= 4: p = i; continue
            seg = slice(s, p + 1); vm = int((vis[seg] & mov[seg]).sum())
            if vm >= 15: runs.append(dict(tag=t, s=int(s), e=int(p + 1), len=int(p + 1 - s), vismov=vm, wrong=int((trk[seg] & ~on[seg]).sum()),
                                          nolock=int((~trk[seg]).sum()), on_any_before=bool(on[max(0, s - 45):s].any())))
            if i is not None: s = p = i
    runs.sort(key=lambda r: -r['len'])
    for r in runs[:3]: print(r)
    if runs: out.append(runs[0])
out.sort(key=lambda r: -r['len']); json.dump(out, open(f'{N}/t36/res/pick36.json', 'w'), indent=1)
print('BEST per rec:'); [print(r) for r in out]
