"""t7f/draw_gain.py SET N: frames with the most background above the 1 % threshold (1-frame cue): now | prev | t7e score | robust-gain score;
prints the robust fit (gain, offset per channel) and the frame's camera step. Out: t7f/draw/gain_*.png"""
import sys, json, os, numpy as np, cv2
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/epi_eval2.py').read().split("if __name__")[0]
exec(src)
set_name, ne = sys.argv[1], int(sys.argv[2])
DR = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/draw'
d = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/res/{set_name}_sensor.npz'); js = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/res/{set_name}_sensor.json'))['meta']
z1, lab, fr = d['z'].astype(np.float32), d['lab'], d['fr']
th = np.quantile(z1[lab == 0], 0.99); bg = lab == 0; nf = fr.max() + 1
f1 = np.bincount(fr[bg], z1[bg] > th, nf) / np.maximum(np.bincount(fr[bg], minlength=nf), 1)
pick = {js[i]['name']: f1[i] for i in np.argsort(-f1)[:ne]}
gen = {'held': gen_held, 'photo_old': gen_photo}.get(set_name)
it = gen('sensor') if gen else gen_twin(set_name, 'sensor')
S = 3; up = lambda a, ip=cv2.INTER_NEAREST: cv2.resize(a, (W * S, H * S), interpolation=ip)
for name, now, prev, R, t, n, dd, K, frac, ign, light, lp in it:
    if name not in pick: continue
    E2.GAIN_MODE[0] = 'ratio'; a, _ = epi_evidence(now, prev, R, t, K, n, dd); E2.GAIN_MODE[0] = 'robust'; b, _ = epi_evidence(now, prev, R, t, K, n, dd)
    hm = lambda z: up(np.dstack([np.zeros_like(z), np.zeros_like(z), np.clip(z / (2 * th), 0, 1)]).__mul__(255).astype(np.uint8))
    im = np.hstack([up(now, cv2.INTER_LINEAR)[..., ::-1], up(prev, cv2.INTER_LINEAR)[..., ::-1], hm(a), hm(b)]).copy()
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    txt = f'{name} bgFP {pick[name]:.2f} rot {ang:.2f}deg |t| {1000 * np.linalg.norm(t):.1f}mm mean now/prev {now.mean():.1f}/{prev.mean():.1f}'
    cv2.putText(im, txt, (4, 14), 0, 0.4, (255, 255, 255), 1); print(txt)
    fn = f"{DR}/gain_{set_name}_{name.replace('/', '_')}.png"; cv2.imwrite(fn, im); print(fn)
