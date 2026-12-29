"""t61b/video61b.py SET TAG A B T61DIR T61BDIR OUT [TITLE]: 3-panel video original | T61 variant | T61b variant (magenta outline + hatch =
detected, green = truth), H.264 avc1 yuv420p via lk51.video (never overwrites, decode-checked)."""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61c')
import common61b as C, numpy as np, cv2
st, tag, a, b, d1, d2, out = sys.argv[1:8]; a, b = int(a), int(b); title = sys.argv[8] if len(sys.argv) > 8 else ''
import lk51 as LK
sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR; TR.patch(C.M)
clip = C.clip_of(st, tag); S = TR.seg(tag)
def regs(d):
    R = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            if a <= f <= b: R[f] = [C.up(p) for oi, p in v]
    return R
R1, R2 = regs(d1), regs(d2); fr = []
for f in range(a, b + 1):
    tm = LK.truth_half(S, clip.Z, f, C.R4)
    p1 = LK.draw_panel(clip.img(f), R1.get(f, []), tm, [f'T61 {title} f{f}'])
    p2 = LK.draw_panel(clip.img(f), R2.get(f, []), tm, ['T61b (fixes)'])
    fr.append(np.hstack([p1, np.full((640, 6, 3), 255, np.uint8), p2[:, 364:]]))
print(LK.video(fr, out, fps=10))
