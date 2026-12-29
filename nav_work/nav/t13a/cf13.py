"""t13a/cf13.py SUF: counterfactual of the trust rule on lockfeat_SUF.json (no replay): a lock is cut at its KMAX-th net
frame unless >= NS of its net frames so far had epi mean on its blob >= TE. Prints for a grid: on-target frames lost,
wrong frames removed, visible-wrong frames removed, locks cut by class. First-order only (no relock, no ban)."""
import sys, json, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'
L = json.load(open(f'{O}/lockfeat_{sys.argv[1]}.json'))
fz = {}
def per_frame(x):
    # on / wrong / vw per frame offset of this lock (re-read lazily from the frames npz)
    k = (x['tag'])
    if k not in fz:
        Z = np.load(f"{O}/frames_{x['tag']}_rp_{sys.argv[1]}_v.npz"); fz[k] = (Z['trk'], Z['vis'], Z['on'])
    trk, vis, on = fz[k]; a = x['i0']; b = a + x['n']
    return on[a:b], (trk & ~on)[a:b], (trk & vis & ~on)[a:b]
print('totals: on', sum(x['on'] for x in L), 'wrong', sum(x['wrong'] for x in L), 'vw', sum(x['vw'] for x in L), 'locks', len(L))
for TE in (1.0, 2.0, 4.0, 8.0):
    for NS in (1, 2):
        for KM in (2, 3, 4, 6):
            lo = rw = rv = 0; cut = {'good': 0, 'bad': 0, 'mix': 0}
            for x in L:
                ev = x['ev']
                if len(ev) < KM: continue
                ns = sum(1 for a in ev[:KM] if a[1] is not None and a[2] > 0 and a[1] >= TE)
                if ns >= NS: continue
                off = ev[KM - 1][0] + 1
                o, w, v = per_frame(x)
                lo += int(o[off:].sum()); rw += int(w[off:].sum()); rv += int(v[off:].sum()); cut[x['cls']] += 1
            print(f'TE {TE:4.1f} NS {NS} KMAX {KM}: on lost {lo:5d}  wrong removed {rw:5d}  vis-wrong removed {rv:5d}  cut {cut}')
