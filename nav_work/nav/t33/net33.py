"""t33/net33.py SETTING A CDA B CDB: sim held-out net level (as t31/net31.py sanity: raw cached mask vs sim truth at 90x160, frames with
mover >= 20 net px, not unk) per domain / source set: recall mean, flagged (> 2 %), bg FP %, for nets A and B (their sim caches);
paired per-sequence recall diff B - A with sequence-bootstrap 95 % CI. -> res/net33_SETTING_B.txt"""
import sys, glob, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); import sim31
st, A, CDA, B, CDB = sys.argv[1:6]


def cache_masks(CD, tag):
    out = {}
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])):
            sh = tuple(z[f'shape_{j}']); out[int(z[f'i_{j}'])] = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh)
    return out


tonet = lambda m: cv2.resize(m.astype(np.float32), (90, 160), interpolation=cv2.INTER_AREA)
agg = {}; rng = np.random.default_rng(0)
for d in sim31.DOMAINS:
    for q in sim31.seqs(d):
        tag = q.replace('/', '__') + '_' + st; MA, MB = cache_masks(CDA, tag), cache_masks(CDB, tag)
        if not MA or not MB: continue
        Z = sim31.truth(q)
        rr = {A: [], B: []}; ff = {A: [], B: []}
        for i in sorted(set(MA) & set(MB)):
            if Z['unk'][i]: continue
            tr = tonet(Z['mv'][i]) > 0
            if tr.sum() < 20: continue
            for n, M in ((A, MA), (B, MB)):
                pr = tonet(M[i]) > 0.5; rr[n].append(pr[tr].mean()); ff[n].append(pr[~tr].mean())
        if not rr[A]: continue
        for key in (d, 'ALL'):
            g = agg.setdefault(key, {'r': {A: [], B: []}, 'f': {A: [], B: []}, 'seq': []})
            for n in (A, B): g['r'][n] += rr[n]; g['f'][n] += ff[n]
            g['seq'].append(np.mean(rr[B]) - np.mean(rr[A]))
lines = [f'T33 sim net level setting {st}: raw cached mask (before F1 gate); per frame recall mean / flagged >2% / bg FP %; paired seq recall diff {B}-{A}']
for k, g in agg.items():
    s = []
    for n in (A, B):
        r = np.array(g['r'][n]); s.append(f"{n} recall {100 * r.mean():5.1f} flagged {100 * (r > 0.02).mean():5.1f} bgFP {100 * np.nanmean(g['f'][n]):.3f}")
    dd = np.array(g['seq']); bs = [rng.choice(dd, len(dd)).mean() for _ in range(4000)]
    lines.append(f"{k:8s} frames {len(g['r'][A]):5d} seqs {len(dd):3d} | " + ' | '.join(s) + f" | diff {100 * dd.mean():+.2f} [{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}]")
print('\n'.join(lines)); open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t33/res/net33_{st}_{B}.txt', 'w').write('\n'.join(lines) + '\n')
