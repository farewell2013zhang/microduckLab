"""t61/vidsim61.py CDIR TAG A B OUT.mp4 [REFDIR]: H.264 (avc1, yuv420p) video of frames A..B of a twin-fresh / vision-sim tag: original | result
(lk51.draw_panel: magenta outline + hatch = detected, green = truth, cyan = spill blob), 6 fps; with REFDIR a third panel shows the reference
(NEW) result. Never overwrites (lk51.video picks a new name); prints ffprobe info + decode check."""
import sys, os, glob, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t59'); import sc59
import numpy as np, cv2
import ref46 as M, lk51 as LK, render44 as R4, truth59 as TR
TR.patch(M)
cdir, tag, A, B, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; ref = sys.argv[6] if len(sys.argv) > 6 else None
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def load(d):
    FR = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        for f, v in pickle.load(open(fn, 'rb'))['frames'].items(): FR[f] = [unpack(p) for _, p in v]
    return FR
clip = M.Clip(tag); S = TR.seg(tag); FR = load(cdir); FR0 = load(ref) if ref else None; ims = []
for f in range(A, B + 1):
    tmh = LK.truth_half(S, clip.Z, f, R4); regs = FR.get(f, [])
    p = LK.draw_panel(clip.img(f), regs, tmh, [f'{os.path.basename(cdir)} f{f}', tag[-26:]], LK.leak_blobs(regs, tmh))
    if FR0 is not None:
        r0 = FR0.get(f, []); p0 = LK.draw_panel(clip.img(f), r0, tmh, ['NEW (ref)', ''], LK.leak_blobs(r0, tmh)); p = np.hstack([p, p0[:, p0.shape[1] // 2:]])
    ims.append(p)
os.makedirs(os.path.dirname(out), exist_ok=True)
print(*LK.video(ims, out, fps=6))
