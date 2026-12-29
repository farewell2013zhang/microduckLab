"""t61c/video61c.py SET TAG A B DIR1 DIR2 OUT LABEL1 LABEL2: original | DIR1 result | DIR2 result (magenta outline + hatch = detected,
green = truth mover; never red), H.264 avc1 yuv420p via lk51.video (never overwrites, decode-checked). SET yard61 uses the y61 class-map
truth (t61/truth), twin / sim the truth59 masks."""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61c')
import common61b as C, numpy as np, cv2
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
    tm = truth(f)
    p1 = LK.draw_panel(clip.img(f), R1.get(f, []), tm, [f'{l1} f{f}'])
    p2 = LK.draw_panel(clip.img(f), R2.get(f, []), tm, [l2])
    fr.append(np.hstack([p1, np.full((640, 6, 3), 255, np.uint8), p2[:, 364:]]))
print(LK.video(fr, out, fps=10))
