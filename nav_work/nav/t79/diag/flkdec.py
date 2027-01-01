"""diag: decompose sim flicker X_g (flick79 definition) of DIR for TAGs into own shadow / own reflection / static shadow-refl / body / other,
and into 'moved' (region present in both frames: displacement) vs 'appear/disappear'."""
import sys, glob, pickle, json, collections
sys.argv_ = sys.argv[:]; N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
D = sys.argv[1]; tags = sys.argv[2:]
sys.argv = ['x', 'x', 'x', 'x', 'x', 'x']; sys.path.insert(0, f'{N}/t79')
import cls79 as CL
import numpy as np, cv2
sys.path.insert(0, f'{N}/t61e'); import pf61e as PF; PC = PF.P
C = CL.C; H, W = C.H, C.W; K9 = np.ones((9, 9), np.uint8); K5 = np.ones((5, 5), np.uint8)
def load(tag):
    FR = {}
    for fn in sorted(glob.glob(f'{D}/{tag}_*.pkl')):
        A = pickle.load(open(fn, 'rb'))
        for f in range(A['a'], A['b'] + 1): FR.setdefault(f, [])
        for f, v in A['frames'].items(): FR[f] = [(o, C.up(p)) for o, p in v]
    return FR
for tag in tags:
    T = CL.Truth(tag); FR = load(tag); cnt = collections.Counter(); cl2 = C.clip_of('sim', tag); ids = collections.Counter(); nfl = 0
    for g in sorted(FR):
        if g - 1 not in FR: continue
        a = np.any([m for _, m in FR[g - 1]], 0) if FR[g - 1] else np.zeros((H, W), bool); b = np.any([m for _, m in FR[g]], 0) if FR[g] else np.zeros((H, W), bool)
        if not a.any() and not b.any(): continue
        Hm, _, _ = PC.rot_H(cl2, g, g - 1)
        wa = cv2.warpPerspective(a.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        tt = cv2.dilate((T.truth(g) | T.truth(g - 1)).astype(np.uint8), K9) > 0
        X = (wa ^ b) & ~tt
        if X.sum() < 30: continue
        nfl += 1; L = T.layers(g); d5 = lambda m: cv2.dilate(m.astype(np.uint8), K5) > 0
        sh, rf = d5(L['sh']), d5(L['rf'])
        for k, m in (('own_sh', X & sh), ('own_rf', X & rf & ~sh), ('stat', X & (L['ssh'] | L['srf']) & ~sh & ~rf), ('body', X & L['body'] & ~sh & ~rf)):
            cnt[k] += int(m.sum())
        cnt['other'] += int((X & ~sh & ~rf & ~L['ssh'] & ~L['srf'] & ~L['body']).sum()); cnt['all'] += int(X.sum())
        cnt['added'] += int((X & b).sum()); cnt['dropped'] += int((X & wa).sum())
        for o, m in FR[g]:
            ids[('out', o // 100000)] += int((X & m).sum())
    print(tag, 'flick', nfl, dict(cnt), dict(ids), flush=True)
# second pass: dropped px by reason (object id gone at g vs region shrunk / moved) for the given tags
for tag in tags:
    FR = load(tag); cl2 = C.clip_of('sim', tag); T = CL.Truth(tag); c2 = collections.Counter(); ex = []
    for g in sorted(FR):
        if g - 1 not in FR or not FR[g - 1]: continue
        Hm, _, _ = PC.rot_H(cl2, g, g - 1)
        b = np.any([m for _, m in FR[g]], 0) if FR[g] else np.zeros((H, W), bool)
        tt = cv2.dilate((T.truth(g) | T.truth(g - 1)).astype(np.uint8), K9) > 0; idg = {o for o, _ in FR[g]}
        for o, m in FR[g - 1]:
            wm = cv2.warpPerspective(m.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            x = int((wm & ~b & ~tt).sum())
            if x == 0: continue
            k = ('gone' if o not in idg else 'same_id') + ('_hold' if o >= 100000 else '_conf') + ('_offtruth' if (m & T.truth(g - 1)).sum() == 0 else '_ontruth')
            c2[k] += x
            if x >= 100 and len(ex) < 8: ex.append((g, o, x, k))
    print(tag, 'dropped by', dict(c2), 'examples', ex, flush=True)
