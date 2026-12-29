"""t13a/acq13.py SUF: recall side of a T13a replay. On net frames where the target is visible and moving (truth speed
>= 0.05) and the tracker is NOT tracking: is there a net blob (cand, after the gates) on the target (centre inside the
truth box +5 px)? its hits / travel (acquire needs hits >= 3 and travel >= 8) and epi. Also per-blob epi of target blobs
vs other blobs (all net frames) -> AUC and quantiles."""
import sys, json, os, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
suf = sys.argv[1]
nf = 0; with_blob = 0; steady = 0; hits_hist = {}; trv = []; et = []; eo = []; n_nt = 0
for tag in TAGS:
    fz = f'{O}/frames_{tag}_rp_{suf}_v.npz'
    if not os.path.exists(fz): continue
    Z = np.load(fz); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
    K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')][:n]
    T = np.load(f'{R9}/{tag}.truth.npz')
    for i in range(n):
        k = K[i]
        if not k['net']: continue
        box = (T['x0'][i], T['y0'][i], T['x1'][i], T['y1'][i])
        ok = vis[i] and np.isfinite(box[0])
        cds = k.get('cd') or []
        intg = []
        for c in cds:
            inside = ok and box[0] - 5 <= c[0] <= box[2] + 5 and box[1] - 5 <= c[1] <= box[3] + 5
            (et if inside else eo).append(c[6] if c[6] is not None else 0.0)
            if inside: intg.append(c)
        if ok and T['speed'][i] >= 0.05 and k['st'] != 'track':
            nf += 1
            if intg:
                with_blob += 1; c = max(intg, key=lambda c: c[3])
                hits_hist[min(c[3], 5)] = hits_hist.get(min(c[3], 5), 0) + 1; trv.append(c[4])
                if c[3] >= 3 and c[4] >= 8: steady += 1
et, eo = np.array(et), np.array(eo)
auc = np.nan
if len(et) and len(eo):
    allv = np.r_[et, eo]; r = allv.argsort().argsort() + 1; auc = (r[:len(et)].sum() - len(et) * (len(et) + 1) / 2) / (len(et) * len(eo))
print(f'{suf}: visible+moving+not-tracking net frames {nf}; with a target blob {with_blob} ({100*with_blob/max(nf,1):.0f}%); of those steady (acquirable) {steady}; hits {dict(sorted(hits_hist.items()))}; travel p50 {np.median(trv) if trv else 0:.1f}')
print(f'   blob epi: target n={len(et)} p10/25/50 {np.percentile(et,10):.2f}/{np.percentile(et,25):.2f}/{np.median(et):.2f}; other n={len(eo)} p50/75/90 {np.median(eo):.2f}/{np.percentile(eo,75):.2f}/{np.percentile(eo,90):.2f}; AUC {auc:.3f}')
