"""t52/draw52.py NAME: error video of a probe (out/p_NAME.pkl) -> draw/vid52_NAME.mp4 (H.264 avc1, never overwritten, checked)"""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t52'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK
name = sys.argv[1]; P = pickle.load(open(f'out/p_{name}.pkl', 'rb')); clip = M.Clip(P['tag']); S = dict(np.load(f'{M.N}/seg44/seg/{P["tag"]}.seg44.npz'))
fr = []
for r in P['rows']:
    f = r['f']; tm = LK.truth_half(S, clip.Z, f, R4)
    regs = [np.unpackbits(m)[:M.H * M.W].reshape(M.H, M.W).astype(bool) for _, m in r['regs']]
    bl = LK.leak_blobs(regs, tm)
    fr.append(LK.draw_panel(clip.img(f), regs, tm, [f'T52 {name} f{f} t{clip.T[f]:.2f}s', f'this frame: {r["err"]}', f'IoU {r["iou"]:.2f} truth {r["npx"]} px'], bl))
print(LK.video(fr, f'draw/vid52_{name}.mp4', fps=10))
