"""t33/draw33.py NAME CACHEDIR [K] [ARMROWS]: draw the K longest false-blob chains (res/chains_NAME_twin.json) at their middle net frame:
original | net mask (magenta, the chain blob outlined yellow) | v19 truth (green). Also writes the chain's median stats in the title.
-> t33/draw/chain_NAME_TAG_fI_nN.jpg (half size)."""
import sys, json, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
from load import load
from truth19 import truth_v19
name, CD = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 10
R = json.load(open(f'{N}/t33/res/chains_{name}_twin.json'))
C = sorted([c for c in R['chains'] if c['n'] >= 23], key=lambda c: -c['n'])
seen = []; done = 0
for c in C:
    key = (c['src'], round(c['u'] / 40), round(c['v'] / 40))
    if key in seen: continue
    seen.append(key)
    tag, i = c['src'], c['imid']
    best = None
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])):
            if int(z[f'i_{j}']) <= i: best = (f, j)
    z = np.load(best[0]); j = best[1]; i = int(z[f'i_{j}']); sh = tuple(z[f'shape_{j}'])
    m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)
    Zt = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Zt = {k: Zt[k] for k in Zt.files}; F = load(tag, f'{N}/t9/runs')['F']
    bgr = cv2.imread(F['path'][i]); tm = truth_v19(bgr, Zt, i)[0]
    a = bgr.copy(); a[m] = (0.45 * a[m] + [140, 0, 140]).astype(np.uint8)
    x, y, w, h = c['bb_mid']; cv2.rectangle(a, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 255, 255), 2)
    b = bgr.copy(); b[tm] = (0.45 * b[tm] + [0, 140, 0]).astype(np.uint8)
    txt = f"{tag} f{i} chain {c['n']} netfr ({c['n']/7.5:.0f}s) area {c['area']:.0f} epi {c['e']:.2f} q99 {c['q99']:.2f} q {c['q']:.2f} turn {c['turn']:.2f} awon {c.get('aw_on','-')}"
    img = np.hstack([bgr, a, b]); cv2.putText(img, txt, (6, 22), 0, 0.6, (255, 255, 255), 2)
    p = f'{N}/t33/draw/chain_{name}_{tag}_f{i}_n{c["n"]}.jpg'
    cv2.imwrite(p, cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
    done += 1
    if done >= K: break
