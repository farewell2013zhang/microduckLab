"""t33/draw33s.py A CDA B CDB [K]: target frames that A detects and B loses (net22 det), split moving / stopped (<= 0.1 m/s), grouped
in runs per rec; draws the K longest runs of each kind at their middle net frame: original | B mask (magenta) | A mask | v19 truth
(green). -> t33/draw/lost_{stopped|moving}_B_TAG_fI_nN.jpg (half size). Prints run counts."""
import sys, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
from load import load
from truth19 import truth_v19
A, CDA, B, CDB = sys.argv[1:5]; K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]


def mask_at(CD, tag, i):
    best = None
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])):
            if int(z[f'i_{j}']) <= i: best = (f, j)
    z = np.load(best[0]); j = best[1]; sh = tuple(z[f'shape_{j}'])
    return np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)


runs = {'stopped': [], 'moving': []}
for t in TAGS:
    za, zb = np.load(f'{N}/t22/res/net_{A}_{t}.npz'), np.load(f'{N}/t22/res/net_{B}_{t}.npz')
    assert (za['i'] == zb['i']).all()
    ok = za['vis'] & ~za['unk'].astype(bool)
    for kind, sel in (('stopped', za['speed'] <= 0.1), ('moving', za['speed'] > 0.1)):
        lost = ok & sel & za['det'].astype(bool) & ~zb['det'].astype(bool)
        k = 0
        while k < len(lost):
            if lost[k]:
                k0 = k
                while k < len(lost) and lost[k]: k += 1
                runs[kind].append((k - k0, t, int(za['i'][(k0 + k - 1) // 2]), float(za['dist'][(k0 + k - 1) // 2])))
            k += 1
for kind, R in runs.items():
    R.sort(key=lambda r: -r[0])
    print(f"{kind}: runs lost by {B} (det by {A}): {len(R)}, frames {sum(r[0] for r in R)}, >= 8 net frames {sum(1 for r in R if r[0] >= 8)}")
    for n, tag, i, dist in R[:K]:
        F = load(tag, f'{N}/t9/runs')['F']; bgr = cv2.imread(F['path'][i])
        Zt = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Zt = {k: Zt[k] for k in Zt.files}; tm = truth_v19(bgr, Zt, i)[0]
        pans = [bgr]
        for CD in (CDB, CDA):
            m = mask_at(CD, tag, i); a = bgr.copy(); a[m] = (0.45 * a[m] + [140, 0, 140]).astype(np.uint8); pans.append(a)
        b = bgr.copy(); b[tm] = (0.45 * b[tm] + [0, 140, 0]).astype(np.uint8); pans.append(b)
        img = np.hstack(pans)
        cv2.putText(img, f"{tag} f{i} {kind} target lost by {B} for {n} net frames, dist {dist:.1f} m | panels: original, {B}, {A}, truth", (6, 22), 0, 0.6, (255, 255, 255), 2)
        p = f'{N}/t33/draw/lost_{kind}_{B}_{tag}_f{i}_n{n}.jpg'
        cv2.imwrite(p, cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
