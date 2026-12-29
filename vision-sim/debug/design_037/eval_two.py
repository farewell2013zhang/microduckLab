import sys, numpy as np, cv2
sys.path.insert(0, '.')
import light_edge_teacher as LT, light_edge_eval as LE
LE.LIGHT = ('shadow', 'reflection', 'highlight'); LE.BOUNDARY = ('occlusion', 'between', 'texture', 'shading')
SP = sys.argv[1]; keys = np.load(f'{SP}/intrinsic_albedo_v2.npz')['keys']; LT.SIDE = 1.5
z = np.load(f'{SP}/rind_v2_maps.npz'); rk = list(z['keys'])
clips = {}; S = {'chroma rule': [], 'RINDNet I/(all four)': []}; K = []
for key in keys:
    path, t = key.rsplit(':', 1); t = int(t)
    if path not in clips: clips[path] = LE.prepare(path)
    c = clips[path]; img = c['img'][t]; gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs, n = LT.edges(gray, max(LT.noise_sigma(gray), 0.5))
    f = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0.7) + 1.0
    s = f.sum(-1, keepdims=True); logI = np.log(s[..., 0]); chrom = f / s
    side = lambda a, k: LT.sample(a.astype(np.float32), xs + k * LT.SIDE * n[:, 0], ys + k * LT.SIDE * n[:, 1])
    dI = np.abs(side(logI, 1) - side(logI, -1)).ravel()
    dC = np.abs(side(chrom, 1) - side(chrom, -1)).sum(1) / np.maximum(side(chrom, 1) + side(chrom, -1), 1e-3).mean(1) * 0.5
    S['chroma rule'].append(dI / (dI + dC + 1e-6))
    i = rk.index(key); g = {k: LT.sample(z[f'{k}_{i}'].astype(np.float32), xs.astype(np.float64), ys.astype(np.float64)).ravel() for k in 'RIND'}
    S['RINDNet I/(all four)'].append(g['I'] / (g['I'] + g['N'] + g['R'] + g['D'] + 1e-6))
    K.append(LE.kinds(c, t, ys, xs, n))
k = {name: np.concatenate([d[name] for d in K]) for name in K[0]}

import train_light as TL
L = k['shadow'] | k['reflection'] | k['highlight']; B = k['occlusion'] | k['between'] | k['texture'] | k['shading']
light, bound = ~k['noise'] & L & ~B, ~k['noise'] & B & ~L
print('edges: light', light.sum(), ' non-light', bound.sum(), ' both kinds at once (left out)', (~k['noise'] & L & B).sum())
for name, s in S.items():
    s = np.concatenate(s); print(f'{name:24s} two-class AUC {TL.auc(np.r_[s[light], s[bound]], np.r_[np.ones(light.sum(), bool), np.zeros(bound.sum(), bool)]):.3f}')
