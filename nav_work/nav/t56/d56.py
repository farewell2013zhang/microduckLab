"""t56/d56.py: diagnostic drawings (draw/). Per frame and lag: original | |en| (normal flow error vs TRUE flow) | 3 tau53 | verdict
(red = |en| > 3 tau53 (flow error beyond tolerance), yellow = only r1 = D - mdl(true rho) > 3 tau53 (pose/rotation-fit part), grey = mover px
(truth, not scored), blue = true depth edges, green = truth mover outline). Colour scale 0..CMAX half px (turbo). 2x upscaled half-res images.
Summary image per frame: original | number of lags with |en| > 3 tau53 | number with |r1| > 3 tau53 | T53n contradiction flag (con53, static px red)."""
import sys, os, numpy as np, cv2
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t56'; sys.path.insert(0, D)
import m56, ref46 as M
CMAX = 10.0
JOBS = [('t42v_l_s217', 3944, [4, -4, 11, -11]), ('t42v_l_s217', 3950, [4, -4]), ('t42v_l_s233', 2360, [4, -4]), ('t54a_l_s270', 5750, [4, -4])]
if os.environ.get('D56ONE'): JOBS = JOBS[:1]


def cmap(v, m):
    x = np.clip(np.nan_to_num(v) / CMAX * 255, 0, 255).astype(np.uint8); c = cv2.applyColorMap(x, cv2.COLORMAP_TURBO); c[~m] = 40; return c


def up(a): return cv2.resize(a, (a.shape[1] * 2, a.shape[0] * 2), interpolation=cv2.INTER_NEAREST)


def lab(im, t):
    cv2.putText(im, t, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3); cv2.putText(im, t, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); return im


def over(base, te, mv):
    o = base.copy(); o[te] = (255, 120, 0)
    cs, _ = cv2.findContours(mv.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cs, -1, (0, 255, 0), 1); return o


def main():
    os.makedirs(f'{D}/draw', exist_ok=True)
    for tag, r, lags in JOBS:
        fn = f'{D}/scr/tr_{tag}.npz'
        if not os.path.exists(fn): print('no truth', tag); continue
        TR = np.load(fn); TR = {k: TR[k] for k in TR.files}; tf = {int(f): j for j, f in enumerate(TR['frames'])}
        if r not in tf: print('frame not rendered', tag, r); continue
        clip = M.Clip(tag, 'e'); clipt = M.Clip(tag, 't')
        o, E, X = m56.frame(clip, clipt, r, TR, tf[r], 0, np.random.default_rng(0), full=True)
        H, W = m56.H, m56.W; py, px = o['py'].astype(int), o['px'].astype(int)
        img = clip.img(r); te = X['te']; mv = X['mv']; mvd = cv2.dilate(mv.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        f = lambda k: o[k].astype(np.float32)
        nen = np.zeros((H, W), np.float32); nr1 = np.zeros((H, W), np.float32); have = np.zeros((H, W), bool)
        for li, L in enumerate(m56.SL):
            v = o['val'][li] & ~o['occ'][li] & ~o['onm'][li] & np.isfinite(f('en')[li])
            en = np.abs(f('en')[li]); tau = f('tau')[li]; r1 = np.abs(f('D')[li] - f('mdl')[li])
            static = v & ~mvd[py, px]
            nen[py[static], px[static]] += en[static] > 3 * tau[static]; nr1[py[static], px[static]] += r1[static] > 3 * tau[static]; have[py[static], px[static]] = True
            if L not in lags: continue
            A = np.full((H, W), np.nan, np.float32); T = A.copy(); m = np.zeros((H, W), bool)
            A[py[v], px[v]] = en[v]; T[py[v], px[v]] = 3 * tau[v]; m[py[v], px[v]] = True
            ver = (img * 0.35).astype(np.uint8)
            ex = static & (en > 3 * tau); ex1 = static & ~ex & (r1 > 3 * tau)
            ver[py[static & ~ex & ~ex1], px[static & ~ex & ~ex1]] = (200, 200, 200)
            ver[py[ex1], px[ex1]] = (0, 220, 255); ver[py[ex], px[ex]] = (0, 0, 255); ver[py[v & mvd[py, px]], px[v & mvd[py, px]]] = (110, 110, 110)
            st = static
            t1 = f'{tag[-4:]} f{r} lag {L:+d}'
            pans = [lab(up(over(img, te, mv)), t1), lab(up(over(cmap(A, m & ~mvd), te, mv)), f'|en| (0-{CMAX:g}) med {np.median(en[st]):.2f}'),
                    lab(up(over(cmap(T, m & ~mvd), te, mv)), f'3 tau53 med {np.median(3 * tau[st]):.2f}'),
                    lab(up(over(ver, te, mv)), f'red en>3tau {np.mean(en[st] > 3 * tau[st]):.3f} yel r1 {np.mean((r1[st] > 3 * tau[st]) & ~(en[st] > 3 * tau[st])):.3f}')]
            cv2.imwrite(f'{D}/draw/{tag[-4:]}_{r}_lag{L:+d}.jpg', np.hstack(pans), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cnt = lambda a: (lambda c: (c.__setitem__(~have, 40), c)[1])(cv2.applyColorMap(np.clip(a * 255 / 8, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO))
        con = (img * 0.35).astype(np.uint8); cm = X['CON'].astype(bool); s = X['stat']
        con[s & ~cm] = (200, 200, 200); con[s & cm] = (0, 0, 255); con[cm & mvd] = (0, 255, 255)
        pans = [lab(up(over(img, te, mv)), f'{tag[-4:]} f{r}'), lab(up(over(cnt(nen), te, mv)), '#lags en>3tau53 (0-8)'),
                lab(up(over(cnt(nr1), te, mv)), '#lags r1>3tau53 (0-8)'), lab(up(over(con, te, mv)), f'T53n con: static red {cm[s].mean():.3f}, mover yel')]
        cv2.imwrite(f'{D}/draw/{tag[-4:]}_{r}_summary.jpg', np.hstack(pans), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print('drawn', tag, r, flush=True)


if __name__ == '__main__':
    main()
