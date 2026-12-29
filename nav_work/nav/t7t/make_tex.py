"""t7t/make_tex.py [OUT.png]: design 055 T7t - a texture for the twin mover like the training objects (vision-sim
realistic_worlds.py: value noise, patches, fibre streaks). Orange only in brightness: every pixel = the plain mover's
colour (0.85, 0.45, 0.15) x a gain in [0.42, 1.15], so hue and saturation stay those of the plain box (t7/truth.py's HSV
box mask still finds it) and the test isolates texture vs no texture. Pattern: two-tone curved stripes (patterned
ball), blotches (mottle), fur-like streaks (noise stretched along one axis) and fine grain."""
import sys, numpy as np, cv2

OUT = sys.argv[1] if len(sys.argv) > 1 else '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/mover_tex.png'


def noise(rng, h, w, scale, octaves=4):
    out = np.zeros((h, w), np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, int(h / scale * 2 ** o)), max(2, int(w / scale * 2 ** o))
        out += amp * cv2.resize(rng.random((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= 0.5
    out /= tot
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


rng = np.random.default_rng(55)
S = 512
yy, xx = np.mgrid[0:S, 0:S] / S
stripes = (np.sin(2 * np.pi * (3 * xx + 0.6 * np.sin(2 * np.pi * yy))) > 0.2).astype(np.float32)
stripes = cv2.GaussianBlur(stripes, (5, 5), 0)
blot = (noise(rng, S, S, 90, 3) > 0.55).astype(np.float32); blot = cv2.GaussianBlur(blot, (7, 7), 0)
fur = cv2.resize(noise(rng, S, S // 8, 6, 3), (S, S), interpolation=cv2.INTER_CUBIC)   # streaks along x
grain = noise(rng, S, S, 8, 2)
gain = 1.05 - 0.35 * stripes - 0.18 * blot + 0.12 * (fur - 0.5) + 0.06 * (grain - 0.5)
gain = np.clip(gain, 0.42, 1.15)
rgb = np.array([0.85, 0.45, 0.15], np.float32) * 255 * gain[..., None]
cv2.imwrite(OUT, cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
hsv = cv2.cvtColor(cv2.imread(OUT), cv2.COLOR_BGR2HSV).reshape(-1, 3)
print(OUT, 'gain p5/50/95', np.round(np.percentile(gain, [5, 50, 95]), 2), 'H range', hsv[:, 0].min(), hsv[:, 0].max(), 'S min', hsv[:, 1].min(), 'V range', hsv[:, 2].min(), hsv[:, 2].max())
