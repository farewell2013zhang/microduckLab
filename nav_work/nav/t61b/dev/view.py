"""dev viewer: t61b/dev/view.py SET TAG FRAME [OBJ] -> draws S3/S4 objects of the ALL run around FRAME: frames f-8,f-4,f-2,f-1,f,f+2 with the
object mask (at its first frame) warped by rotation into each frame; prints rotation / translation per frame."""
import sys, os, glob, pickle, re
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b')
import common61b as C
import numpy as np, cv2
st, tag, fr = sys.argv[1], sys.argv[2], int(sys.argv[3]); want = int(sys.argv[4]) if len(sys.argv) > 4 else None
clip = C.clip_of(st, tag)
objs = C.extra_objects(st, tag, fr)
for oi, (src, tr) in objs.items():
    if want is not None and oi != want: continue
    if fr not in tr: continue
    f0 = min(tr); m0 = tr[f0]
    print('obj', oi, src, 'frames', f0, max(tr), 'n', len(tr), 'px', int(m0.sum()))
    pans = []
    for g in (f0 - 8, f0 - 4, f0 - 2, f0 - 1, f0, f0 + 2, f0 + 4):
        if not 0 <= g < clip.n: continue
        im = clip.img(g).copy(); w = C.warp(clip, m0, f0, g)
        cs, _ = cv2.findContours(w.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (255, 0, 255), 1)
        if g in tr:
            cs, _ = cv2.findContours(tr[g].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
        R_, t_ = clip.rel(g, g + 1) if g + 1 < clip.n else (np.eye(3), np.zeros(3))
        ang = np.degrees(np.arccos(np.clip((np.trace(R_) - 1) / 2, -1, 1)))
        cv2.putText(im, f'{g} {ang:.1f}d {np.linalg.norm(t_)*100:.1f}cm', (2, 12), 0, 0.35, (255, 255, 255), 1)
        pans.append(im)
    out = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b/dev/v_{tag}_{fr}_{oi}.jpg'
    cv2.imwrite(out, cv2.resize(np.hstack(pans), None, fx=0.75, fy=0.75)); print(out)
