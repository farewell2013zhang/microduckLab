"""t13b/palette.py: hue histogram of saturated pixels in the apartment (frames of a held-out recording, used only to pick
mover colours that colour truth can separate); excludes the orange box hue band 5-16 pixels are counted anyway."""
import cv2, numpy as np, glob, sys
fs = sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs/t7r_l_s8_frames/*.jpg'))[::50]
h = np.zeros(180); n = 0
for f in fs:
    hsv = cv2.cvtColor(cv2.imread(f)[::4, ::4], cv2.COLOR_BGR2HSV); m = (hsv[..., 1] >= 120) & (hsv[..., 2] >= 40)
    h += np.bincount(hsv[..., 0][m], minlength=180); n += m.size
h /= n
for a in range(0, 180, 6): print(a, '%.4f' % h[a:a + 6].sum(), end=' | ')
print('\nframes', len(fs))
