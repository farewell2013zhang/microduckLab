"""t67/probe_info.py SET TAG F0 F1: per-frame truth info (area, speed, centroid) + T66c output regions on the truth."""
import sys, os, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, numpy as np, cv2
st, tag, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); N = C.N
clip = C.clip_of(st, tag); T = np.load(f'{N}/t61/root/diag45/out/{tag}.pose45.npz')['sim_t']; S = np.load(f'{N}/t61/truth/{tag}.stats.npz')
OD = os.environ.get('OD', f'{N}/t66/out/final_T66c/yard61'); FR = {}
for fn in sorted(glob.glob(f'{OD}/{tag}_*.pkl')):
    A = pickle.load(open(fn, 'rb'))
    for f, v in A['frames'].items(): FR[f] = v
print('fps', 1 / np.median(np.diff(T[:50])), 'apx shape', S['apx'].shape)
for f in range(f0, f1 + 1):
    cl = cv2.imread(f'{N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED); tm = cv2.resize((cl == 10).astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(tm); c = (xs.mean(), ys.mean()) if len(xs) else (-1, -1)
    o = [(oi, int((C.up(p) & tm).sum()), int(C.up(p).sum())) for oi, p in FR.get(f, [])]
    print(f, f'{T[f]:.2f}', 'apx', int(S['apx'][f, 0]), 'spd %.2f' % S['spd'][0, f], 'half px', int(tm.sum()), 'cen %.1f %.1f' % c, 'out', o, 'inFR', f in FR)
