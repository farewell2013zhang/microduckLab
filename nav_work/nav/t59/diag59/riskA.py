"""t59/diag59/riskA.py TAG F0 F1: per frame, W2b con px clusters (con under both rotation models, 5x5 bridged): largest cluster on the
truth vs largest cluster elsewhere (risk of seeding from con53)."""
import sys, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR
tag, F0, F1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
on = []; off = []
for f in range(F0, F1 + 1):
    tm = LK.truth_half(S0, Z, f, R4); td = cv2.dilate(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    c = R['maps'][f]['con'] & (R['maps2'][f]['con'] if f in R['maps2'] else True)
    n, lab = cv2.connectedComponents(cv2.dilate(c.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
    a_on = 0; a_off = 0
    for i in range(1, n):
        k = (lab == i) & c; s = int(k.sum())
        if (k & td).sum() >= 0.5 * s: a_on = max(a_on, s)
        else: a_off = max(a_off, s)
    on.append(a_on); off.append(a_off)
print(f'{tag} {F0}-{F1}: largest W2b con cluster ON truth: median {np.median(on):.0f} min {min(on)}; largest cluster ELSEWHERE: median {np.median(off):.0f} max {max(off)}; frames with an elsewhere cluster >= 12 px: {sum(o >= 12 for o in off)}/{len(off)}')
