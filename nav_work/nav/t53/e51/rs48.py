"""t49/rs48.py: re-score the T48 (and T49) still-target flags with user rule 5 (reads t48/out/eval48 or t49/out/eval51, writes nothing
except the printed summary). Usage: rs48.py DIR SET"""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, render44 as R4, eval51 as E, post51 as P
d, sset = sys.argv[1], sys.argv[2]
for tag in E.SETS[sset]:
    clip = M.Clip(tag); Z = clip.Z; T = clip.T; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
    FR = {}
    for fn in glob.glob(f'{d}/{tag}_*.pkl'):
        FR.update(pickle.load(open(fn, 'rb'))['frames'])
    evalf = set()
    for c in E.cases_of(tag):
        for W in (0.5, 1.0):
            i0, i1 = E.windows(tag, T, c, W); evalf.update(f for f in range(i0, i1 + 1) if f in FR)
    old = []; wrong = []; nst = 0
    for f in sorted(evalf):
        if not (Z['tspeed'][f] < 0.05 and Z['npx'][f] >= 40): continue
        nst += 1
        tm = cv2.resize(R4.mask_of(S, f).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
        d8 = cv2.dilate(tm.astype(np.uint8), E.K9) > 0; d16 = cv2.dilate(tm.astype(np.uint8), E.K17) > 0
        if any(P.classify(P.unpack(p), d8, d16)[0] for _, p in FR[f]):
            old.append(f)
            if E.still_wrong(Z, T, f): wrong.append(f)
    print(f'{d.split("/")[-1]} {tag}: still frames {nst}; flagged (old rule) {len(old)} {old[:20]}; WRONG under rule 5 {len(wrong)} {wrong[:20]}', flush=True)
