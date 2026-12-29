"""t50/viewp51.py NAME TAG OUT f1 f2 ...: montage of probe frames: original | detection (magenta) + truth (green) + strict bodies (yellow outline)"""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, render44 as R4, lk51 as LK
name, tag, outp = sys.argv[1:4]; fs = [int(x) for x in sys.argv[4:]]
P = pickle.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/out/probe_{name}.pkl', 'rb'))
clip = M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
un = lambda p: np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
pans = []
for f in fs:
    regs = [un(o['track'][f]) for o in P['res'].values() if f in o['track'] and o['start'] <= f <= o['end']]
    tmh = LK.truth_half(S, Z, f, R4); bl = LK.leak_blobs(regs, tmh)
    pan = LK.draw_panel(clip.img(f), regs, tmh, [f'f{f} sp {Z["tspeed"][f]:.2f}'], bl)
    for b in P['B'].get(f, []):
        if b['strict']:
            cs, _ = cv2.findContours(cv2.resize(un(b['body']).astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(pan[:, 364:], cs, -1, (0, 255, 255), 1)
    pans.append(cv2.resize(pan, (362, 320)))
cv2.imwrite(outp, np.hstack(pans))
