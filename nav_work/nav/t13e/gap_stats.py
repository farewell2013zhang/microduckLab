"""t13e/gap_stats.py: image statistics at the net's input (160x90, INTER_AREA from the stored 320x180) for twin val clips vs
datagen sets. Per frame: luminance mean/std/p2/p98/clip fractions, saturation, colour cast, noise sigma (MAD of x - median3 on
flat pixels), sharpness (hf ratio = var(x-G0.7)/var(x-G2), mean |grad|), edge density (Canny 30/90), low-frequency shading share,
specular share (V>.9 & S<.15), gradient anisotropy (motion blur), frame-to-frame exposure change; mover stats from labels:
area share, mover-vs-ring colour contrast (Lab dE), mover inner texture (lum std inside). Prints medians per set."""
import sys, glob, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import datagen as DG
VS = '/Users/samsung-pc/MicroduckLab/vision-sim/data/'
H, W = 160, 90

def twin_half(l):
    b = l.reshape(l.shape[0] // 2, 2, l.shape[1] // 2, 2).transpose(0, 2, 1, 3).reshape(l.shape[0] // 2, l.shape[1] // 2, 4)
    return np.where((b == 7).any(-1), 7, np.where((b == 1).sum(-1) >= 2, 1, np.where((b == 3).sum(-1) >= 2, 3, 6))).astype(np.uint8)

def fstats(rgb, cls, prev_mean):
    x = rgb.astype(np.float32); g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32); S, V = hsv[..., 1] / 255, hsv[..., 2] / 255
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); gm = np.hypot(gx, gy)
    flat = gm < np.percentile(gm, 30)
    res = g - cv2.medianBlur(g.astype(np.uint8), 3).astype(np.float32)
    noise = 1.4826 * np.median(np.abs(res[flat])) if flat.any() else np.nan
    hf = np.var(g - cv2.GaussianBlur(g, (0, 0), 0.7)) / max(np.var(g - cv2.GaussianBlur(g, (0, 0), 2.0)), 1e-6)
    lf = np.std(cv2.GaussianBlur(g, (0, 0), 8)) / max(np.std(g), 1e-6)
    m = x.reshape(-1, 3).mean(0)
    d = dict(lum=g.mean(), lstd=g.std(), p2=np.percentile(g, 2), p98=np.percentile(g, 98), dark=(g < 8).mean(), sat_clip=(x.max(-1) > 250).mean(),
             sat=S.mean(), castR=(m[0] - m[1]) / m.mean(), castB=(m[2] - m[1]) / m.mean(), noise=noise, hf=hf, grad=gm.mean(),
             edge=(cv2.Canny(g.astype(np.uint8), 30, 90) > 0).mean(), shade=lf, spec=((V > .9) & (S < .15)).mean(),
             aniso=abs(np.log((np.abs(gx).mean() + 1) / (np.abs(gy).mean() + 1))), dexp=abs(g.mean() - prev_mean) if prev_mean is not None else np.nan)
    mv = cls == 1
    d['mv_area'] = mv.mean()
    if mv.sum() >= 6:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ring = cv2.dilate(mv.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~mv & (cls != 7)
        if ring.sum() >= 6:
            d['mv_dE'] = float(np.linalg.norm(lab[mv].mean(0) - lab[ring].mean(0)))
            d['mv_dL'] = float(abs(lab[mv][:, 0].mean() - lab[ring][:, 0].mean()))
        d['mv_tex'] = float(g[mv].std()); d['mv_sat'] = float(S[mv].mean())
        d['mv_edge'] = float((cv2.Canny(g.astype(np.uint8), 30, 90) > 0)[mv].mean())
    return d

def run(name, paths, step):
    rows = []
    for p in paths:
        z = np.load(p); rgb, lab = z['rgb'], z['label']; pm = None
        for f in range(0, len(rgb), step):
            fr = cv2.resize(rgb[f], (W, H), interpolation=cv2.INTER_AREA)
            l = lab[f]; c = (twin_half(l) if 'twin' in p else DG._half_label(l)) if l.shape != (H, W) else l
            c = c & 7
            d = fstats(fr, c, pm); pm = d['lum']; rows.append(d)
    keys = sorted({k for r in rows for k in r})
    out = {k: float(np.nanmedian([r.get(k, np.nan) for r in rows])) for k in keys}
    out.update({k + '_iqr': float(np.subtract(*np.nanpercentile([r.get(k, np.nan) for r in rows], [75, 25]))) for k in ['lum', 'lstd', 'noise', 'hf', 'edge', 'sat', 'mv_dE', 'mv_tex']})
    out['n'] = len(rows); return out

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    def pick(d, n): ps = sorted(glob.glob(VS + d + '/*.npz')); return [ps[i] for i in sorted(rng.choice(len(ps), min(n, len(ps)), replace=False))]
    sets = {'twin_val': (pick('twin_t13c_val', 120), 3), 'old': (pick('datagen', 15), 6), 'gen': (pick('datagen_gen', 15), 6),
            't7f': (pick('datagen_t7f', 15), 6), 't7t': (pick('datagen_t7t', 15), 6), 't13c': (pick('datagen_t13c', 15), 6)}
    R = {k: run(k, *v) for k, v in sets.items()}
    json.dump(R, open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e/res/gap_stats.json', 'w'), indent=1)
    keys = [k for k in R['twin_val'] if k != 'n']
    print('stat'.ljust(12) + ''.join(k.rjust(9) for k in R))
    for k in keys: print(k.ljust(12) + ''.join(f'{R[s].get(k, np.nan):9.3f}' for s in R))
    print('n'.ljust(12) + ''.join(f'{R[s]["n"]:9d}' for s in R))
