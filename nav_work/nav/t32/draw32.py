"""t32/draw32.py NET SFX N: draw step-1 checks (original end frame | h2 c3m3 | 039 check); green = truth, red = c3m3 lock, blue = 039 end mask.
Picks per kind up to N checks (S1 truth-seeded fails/holds, S2, S3 false alarms). Writes draw/chk_<kind>_<oc>_<tag>_f<end>_<net><sfx>.jpg."""
import sys, json, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7q', 't7', 't8', 't19/truth'): sys.path.insert(0, f'{N}/{p}')
import common
common.RUNS = f'{N}/t9/runs'
from truth19 import truth_v19
net, sfx, nmax = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '', int(sys.argv[3]) if len(sys.argv) > 3 else 3
rs = [json.loads(l) for f in sorted(glob.glob(f'{N}/t32/chk/*_{net}{sfx}.jsonl')) for l in open(f)]
sel = []
for kind, seed, ocs in (('S1', 'truth', ('seg_fail',)), ('S1', 'truth', ('still', 'mov')), ('S1', 'truth', ('lost',)), ('S2', 'h2', ('mov',)), ('S2', 'h2', ('still', 'seg_fail')), ('S3', 'h2', ('still', 'seg_fail'))):
    q = [r for r in rs if r['kind'] == kind and r['seed'] == seed and r['oc'] in ocs]
    sel += q[::max(1, len(q) // nmax)][:nmax]
cont = lambda im, m, c: cv2.drawContours(im, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, c, 2)
for r in sel:
    tag, e = r['tag'], r['end']; F = common.load(tag, common.RUNS)['F']; bgr = cv2.imread(F['path'][e])
    Z = dict(np.load(f'{N}/t19/truth/{tag}.truth19.npz')); tm = truth_v19(bgr, Z, e)[0] if Z['inview'][e] > 0 else np.zeros(bgr.shape[:2], bool)
    a = bgr.copy(); cont(a, tm, (0, 255, 0))
    if r['h2_trk'] and r['h2_uv'][0] is not None: cv2.drawMarker(a, (int(r['h2_uv'][0]), int(r['h2_uv'][1])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
    b = bgr.copy(); cont(b, tm, (0, 255, 0))
    M = np.load(f'{N}/t32/chk/{tag}_{net}{sfx}.npz'); key = f"{r['kind']}_{r['seed']}_{r['s']}"
    if key in M.files:
        m = np.unpackbits(M[key])[:320 * 180].reshape(320, 180).astype(np.uint8); m = cv2.resize(m, (360, 640), interpolation=cv2.INTER_NEAREST); cont(b, m, (255, 0, 0))
    if 'seed_uv' in r: cv2.circle(b, tuple(int(x / (float(sfx[2:]) / 100 if sfx else 1)) for x in r['seed_uv']), 6, (255, 255, 0), 2)
    for im, t in ((a, 'h2 c3m3'), (b, f"039 {net}{sfx}: {r['oc']} {r['states']}")): cv2.putText(im, t, (5, 20), 0, 0.5, (0, 0, 0), 3); cv2.putText(im, t, (5, 20), 0, 0.5, (255, 255, 255), 1)
    out = f"{N}/t32/draw/chk_{r['kind']}_{r['oc']}_{tag}_f{e}_{net}{sfx}.jpg"; cv2.imwrite(out, np.hstack([bgr, a, b])); print(out)
