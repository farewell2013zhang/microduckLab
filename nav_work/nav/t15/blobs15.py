"""t15/blobs15.py CACHEDIR TAG [EVERY]: net false blobs per frame from a replay's net cache (raw net mask before the F1 epi gate,
full size 640x360), as t13b/eval_pr.py: blobs = connected components >= 64 px; TRUE if >= 20 % lies on the T7v truth box
dilated 10 px, else FALSE. Also mover recall (share of truth box pixels flagged) on frames with box >= 40 px and >= 0.05 m/s.
Every EVERY-th net frame (default 2). Cannot-tell frames skipped. Prints one line; writes t15/res/blobs_CACHEDIRNAME_TAG.json."""
import sys, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t13b'); import twinio
cd, tag = sys.argv[1], sys.argv[2]; ev = int(sys.argv[3]) if len(sys.argv) > 3 else 2
F, Z, pose, ok = twinio.setup(tag)
k = ker = np.ones((21, 21), np.uint8)
nf = fb = tb = 0; rec = []; fr_fb = 0; j = 0
for f in sorted(glob.glob(f'{cd}/{tag}.c*.npz')):
    z = np.load(f)
    for q in range(int(z['n'])):
        j += 1
        if j % ev: continue
        i = int(z[f'i_{q}']); sh = tuple(z[f'shape_{q}'])
        m = np.unpackbits(z[f'mask_{q}'])[:sh[0] * sh[1]].reshape(sh).astype(np.uint8)
        bgr = cv2.imread(F['path'][i]); tm, amb = twinio.truth(bgr, Z, i)
        if amb: continue
        nf += 1
        dil = cv2.dilate(tm.astype(np.uint8), ker) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        nfalse = 0
        for c in range(1, n):
            if st[c, 4] < 64: continue
            on = dil[lab == c].mean()
            if on >= 0.2: tb += 1
            else: nfalse += 1
        fb += nfalse; fr_fb += nfalse > 0
        if tm.sum() >= 40 and Z['speed'][i] >= 0.05: rec.append(float(m[tm].mean()))
rec = np.array(rec)
out = dict(tag=tag, frames=nf, false_blobs_per_frame=fb / max(nf, 1), frames_with_false=fr_fb / max(nf, 1), true_blobs=tb,
           mov_frames=len(rec), mov_recall=float(rec.mean()) if len(rec) else None, det10=float((rec >= 0.1).mean()) if len(rec) else None)
json.dump(out, open(f"{N}/t15/res/blobs_{cd.rstrip('/').split('/')[-1]}_{tag}.json", 'w'))
print(f"{cd.split('/')[-1]} {tag}: frames {nf} false blobs/f {out['false_blobs_per_frame']:.2f} frames w/ false {100*out['frames_with_false']:.1f}% | moving frames {len(rec)} recall {out['mov_recall']:.3f} det>=10% {100*out['det10']:.1f}%")
