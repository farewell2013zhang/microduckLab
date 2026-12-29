"""t32/draw32s.py NET SFX N: draw sim step-1 checks (chks/): original end frame | h2 c3m3 | 039 check; green = truth movers, red = c3m3 lock, blue = 039 end mask.
Writes draw/chks_<kind>_<oc>_<seq>_f<end>_<net><sfx>.jpg."""
import sys, json, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t31'); import sim31
net, sfx, nmax = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '', int(sys.argv[3]) if len(sys.argv) > 3 else 3
rs = [json.loads(l) for f in sorted(glob.glob(f'{N}/t32/chks/*_{net}{sfx}.jsonl')) for l in open(f)]
cls = lambda r: 'seg_fail' if r['oc'] == 'seg_fail' else ('held' if (r['ov_truth'] or 0) >= 0.5 else 'wrong') if r['oc'] in ('still', 'mov') else 'lost'
sel = []
for kind, seed, c in (('S1', 'truth', 'seg_fail'), ('S1', 'truth', 'wrong'), ('S1', 'truth', 'lost'), ('S1', 'truth', 'held')):
    q = [r for r in rs if r['kind'] == kind and r['seed'] == seed and cls(r) == c]
    sel += q[::max(1, len(q) // nmax)][:nmax]
cont = lambda im, m, col: cv2.drawContours(im, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, col, 2)
for r in sel:
    tag, e = r['tag'], r['end']; seq = tag.replace('__', '/')
    bgr = next(sim31.frames(seq, 'E', e, e + 1))['bgr']; tm = np.asarray(sim31.truth(seq)['mv'][e], bool)
    a = bgr.copy(); cont(a, tm, (0, 255, 0))
    if r['h2_trk'] and r['h2_uv'][0] is not None: cv2.drawMarker(a, (int(r['h2_uv'][0]), int(r['h2_uv'][1])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
    b = bgr.copy(); cont(b, tm, (0, 255, 0))
    M = np.load(f'{N}/t32/chks/{tag}_{net}{sfx}.npz'); key = f"{r['kind']}_{r['seed']}_{r['s']}"
    if key in M.files:
        h2, w2 = (bgr.shape[0] + 1) // 2, (bgr.shape[1] + 1) // 2
        m = np.unpackbits(M[key])[:h2 * w2].reshape(h2, w2).astype(np.uint8); m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST); cont(b, m, (255, 0, 0))
    for im, t in ((a, 'h2 c3m3'), (b, f"039 {net}{sfx}: {cls(r)} {r['states']}")): cv2.putText(im, t, (5, 20), 0, 0.5, (0, 0, 0), 3); cv2.putText(im, t, (5, 20), 0, 0.5, (255, 255, 255), 1)
    out = f"{N}/t32/draw/chks_{r['kind']}_{cls(r)}_{tag.split('__')[-1]}_f{e}_{net}{sfx}.jpg"; cv2.imwrite(out, np.hstack([bgr, a, b])); print(out)
