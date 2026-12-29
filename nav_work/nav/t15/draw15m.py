"""t15/draw15.py NET TAG [NBEST] [NWORST]: original | net mask with the sensors' step (base) | net mask with the refined step (STEPFIX),
red = net mask outside the (dilated) truth box, green outline = truth box. Picks the frames where the refinement removed the most
false pixels and the ones where it added the most; 5th arg NLOST: frames where it lost the most mover (truth) pixels. Out: t15/draw/sf_NET_TAG_fI_{better|worse}.jpg (half size)."""
import os, sys, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t13b'); import twinio
PFX = os.environ.get('DRAW_PFX', 'sf'); net, tag = sys.argv[1], sys.argv[2]; nb = int(sys.argv[3]) if len(sys.argv) > 3 else 2; nw = int(sys.argv[4]) if len(sys.argv) > 4 else 1
F, Z, pose, ok = twinio.setup(tag)
def masks(cd):
    out = {}
    for f in sorted(glob.glob(f'{cd}/{tag}.c*.npz')):
        z = np.load(f)
        for q in range(int(z['n'])):
            sh = tuple(z[f'shape_{q}']); out[int(z[f'i_{q}'])] = (z[f'mask_{q}'], sh)
    return out
A, B = masks(f'{N}/t13e/cache_{net}'), masks(f'{N}/t15/cache_{os.environ.get("DRAW_B", "sf")}_{net}')
un = lambda p: np.unpackbits(p[0])[:p[1][0] * p[1][1]].reshape(p[1]).astype(bool)
ker = np.ones((21, 21), np.uint8); sc = []; rl = []
for i in sorted(set(A) & set(B))[::3]:
    bgr = cv2.imread(F['path'][i]); tm, amb = twinio.truth(bgr, Z, i)
    if amb: continue
    dil = cv2.dilate(tm.astype(np.uint8), ker) > 0
    sc.append((int((un(A[i]) & ~dil).sum()) - int((un(B[i]) & ~dil).sum()), i)); rl.append((int((un(A[i]) & tm).sum()) - int((un(B[i]) & tm).sum()), i, int(tm.sum())))
sc.sort()
def draw(i, kind):
    bgr = cv2.imread(F['path'][i]); tm, _ = twinio.truth(bgr, Z, i); dil = cv2.dilate(tm.astype(np.uint8), ker) > 0
    panes = [bgr.copy()]
    for M_, name in ((un(A[i]), 'base step'), (un(B[i]), 'refined step (STEPFIX, MAXDEG 0.6)')):
        p = bgr.copy(); p[M_ & ~dil] = (0.4 * p[M_ & ~dil] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        p[M_ & dil] = (0.4 * p[M_ & dil] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
        cs, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(p, cs, -1, (0, 255, 0), 2)
        cv2.putText(p, f'{name}: false px {int((M_ & ~dil).sum())}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2); panes.append(p)
    cv2.putText(panes[0], f'{tag} f{i} original', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    im = cv2.resize(np.concatenate(panes, 1), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    p = f'{N}/t15/draw/{PFX}_{net}_{tag}_f{i}_{kind}.jpg'; cv2.imwrite(p, im); print(p)
for d, i in sc[::-1][:nb]: draw(i, 'better')
for d, i in sc[:nw]: draw(i, 'worse')
NL = int(sys.argv[5]) if len(sys.argv) > 5 else 0   # T15: frames where the refinement lost the most mover pixels (recall)
rl.sort()
for d, i, a in rl[::-1][:NL]: draw(i, 'lostmover')
r = np.array([(d, a) for d, i, a in rl if a >= 400]); print(f'mover px lost by the refinement (box >= 400 px): mean {r[:,0].mean():.0f} of {r[:,1].mean():.0f}, frames losing > 30 %: {np.mean(r[:,0] > 0.3 * r[:,1]):.3f}, gaining > 30 %: {np.mean(r[:,0] < -0.3 * r[:,1]):.3f}')
v = np.array([d for d, _ in sc]); print(f'{tag}: frames {len(v)}; false px removed by the refinement: mean {v.mean():.0f}/frame, better {np.mean(v > 500):.2f} worse {np.mean(v < -500):.2f} (|d| > 500 px)')
