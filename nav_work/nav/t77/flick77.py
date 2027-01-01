"""t77/flick77.py ST NAME OUTJSON DIR1 [DIR2 ...] -- TAG [TAG ...]: temporal-stability metric (T77 item 5) and change-vs-truth audit.
Per sequence, over consecutive chunk frames g-1, g where both have output: P = union of output regions; the previous union is warped into g
by the camera rotation (static); X_g = (P_g xor warp(P_{g-1})) minus the dilated (by 4 px) truth of g and g-1 (area outside truth).
- flicker frame: |X_g| >= FMIN px (area added or dropped outside truth);  fl_rate = flicker frames / compared pairs;  sd_out = mean |X_g|.
- also, for DIR2.. vs DIR1: px removed / added vs DIR1 on truth (dilated 2 px) and off truth (the change audit).
Uses the vision-sim / twin truth (truth59)."""
import sys, os, glob, pickle, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t59'); import sc59, truth59 as TR
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t66', f'{N}/t61e'): sys.path.insert(0, p)
import ref46 as M, render44 as R4, lk51 as LK
import common61b as C, pf61e as PF
import numpy as np, cv2
TR.patch(M); PC = PF.P
st, name, oj = sys.argv[1], sys.argv[2], sys.argv[3]; i = sys.argv.index('--'); dirs = sys.argv[4:i]; tags = sys.argv[i + 1:]
FMIN = int(os.environ.get('FMIN', 30)); K9 = np.ones((9, 9), np.uint8); K5 = np.ones((5, 5), np.uint8)
def up(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def load(d, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        A = pickle.load(open(fn, 'rb'))
        for f in range(A['a'], A['b'] + 1): FR.setdefault(f, np.zeros((M.H, M.W), bool))
        for f, v in A['frames'].items():
            u = np.zeros((M.H, M.W), bool)
            for oi, p in v: u |= up(p)
            FR[f] = u
    return FR
res = dict(name=name, dirs=dirs, per_tag={}, tot=[dict(pairs=0, flick=0, sd=0.0) for _ in dirs], audit=[dict(rem_on=0, rem_off=0, add_on=0, add_off=0, frames=0) for _ in dirs])
for tag in tags:
    clip = M.Clip(tag); S = TR.seg(tag); cl2 = C.clip_of(st, tag); FRS = [load(d, tag) for d in dirs]
    fs = sorted(set.intersection(*[set(F) for F in FRS])); TH = {}
    def th(g):
        if g not in TH: TH[g] = LK.truth_half(S, clip.Z, g, R4) if 0 <= g < clip.n else np.zeros((M.H, M.W), bool)
        return TH[g]
    pt = []
    for di, F in enumerate(FRS):
        t = dict(pairs=0, flick=0, sd=0.0)
        for g in fs:
            if g - 1 not in F: continue
            a, b = F[g - 1], F[g]
            if not a.any() and not b.any(): continue
            Hm, _, _ = PC.rot_H(cl2, g, g - 1)
            wa = cv2.warpPerspective(a.astype(np.uint8), Hm, (M.W, M.H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            tt = cv2.dilate((th(g) | th(g - 1)).astype(np.uint8), K9) > 0
            x = int(((wa ^ b) & ~tt).sum()); t['pairs'] += 1; t['sd'] += x; t['flick'] += x >= FMIN
        pt.append(dict(t, fl_rate=round(t['flick'] / max(t['pairs'], 1), 4), sd_out=round(t['sd'] / max(t['pairs'], 1), 1)))
        for k in ('pairs', 'flick', 'sd'): res['tot'][di][k] += t[k]
        if di:
            au = res['audit'][di]
            for g in fs:
                a, b = FRS[0][g], F[g]
                if (a ^ b).any():
                    t2 = cv2.dilate(th(g).astype(np.uint8), K5) > 0; au['frames'] += 1
                    au['rem_on'] += int((a & ~b & t2).sum()); au['rem_off'] += int((a & ~b & ~t2).sum()); au['add_on'] += int((b & ~a & t2).sum()); au['add_off'] += int((b & ~a & ~t2).sum())
    res['per_tag'][tag] = pt
for t in res['tot']: t['fl_rate'] = round(t['flick'] / max(t['pairs'], 1), 4); t['sd_out'] = round(t['sd'] / max(t['pairs'], 1), 1)
json.dump(res, open(oj, 'w'), indent=0)
print(json.dumps(dict(name=name, tot=res['tot'], audit=res['audit'][1:])))
