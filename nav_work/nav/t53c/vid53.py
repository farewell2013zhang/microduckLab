"""t53c/vid53.py SRC TAG A B NAME: H.264 video (original | result) of a probe / eval source over A-B -> draw/vid53_NAME.mp4 (ffprobe + full decode check)"""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53c'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK, prb53 as PR
src, tag, a, b, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
clip = M.Clip(tag); S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz')); FR = PR.frames(src, tag); fr = []
for f in range(a, b + 1):
    tmh = LK.truth_half(S, clip.Z, f, R4); regs = FR.get(f, []); bl = LK.leak_blobs(regs, tmh)
    fr.append(LK.draw_panel(clip.img(f), regs, tmh, [f'T53 {tag[-4:]} f{f} t{clip.T[f]:.2f}', f"speed {clip.Z['tspeed'][f]:.2f} spill {len(bl)}"], bl))
print(LK.video(fr, f'{PR.D}/draw/vid53_{name}.mp4', fps=10))
