"""t61d/video61d.py SET TAG A B DIR1 DIR2 OUT LABEL1 LABEL2: original | DIR1 result | DIR2 result with draw61d panels (title above, legend
below the image; magenta outline + hatch = detected, green = truth; never red), H.264 libx264 yuv420p via lk51.video (never overwrites,
decode-checked with ffmpeg -v error -f null)."""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e')
import common61b as C, numpy as np, cv2, draw61d as DR
st, tag, a, b, d1, d2, out, l1, l2 = sys.argv[1:10]; a, b = int(a), int(b)
import lk51 as LK
clip = C.clip_of(st, tag)
if st == 'yard61':
    sys.path.insert(0, f'{C.N}/t60'); from draw60 import half
    truth = lambda f: half(cv2.imread(f'{C.N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED) >= 10)

else:
    sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR; TR.patch(C.M); S = TR.seg(tag)
    truth = lambda f: LK.truth_half(S, clip.Z, f, C.R4)
def regs(d):
    R = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            if a <= f <= b: R[f] = [C.up(p) for oi, p in v]
    return R
R1, R2 = regs(d1), regs(d2); fr = []
for f in range(a, b + 1):
    tm = truth(f); im = clip.img(f)
    p1 = DR.panel(im, R1.get(f, []), tm, [f'{tag} f{f}', f'middle: {l1}', f'right: {l2}'])
    p2 = DR.panel(im, R2.get(f, []), tm, ['', '', ''])
    fr.append(np.hstack([p1, np.full((p1.shape[0], 6, 3), 255, np.uint8), p2[:, DR.PW + 4:]]))
print(LK.video(fr, out, fps=8))
