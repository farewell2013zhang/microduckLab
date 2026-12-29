"""t41/draw41.py OUTDIR TAG F [F...] [--out DIR]: original | result (truth green, label red; text = state) | cue map
(fg solid red, amb yellow, light cyan, arrival blue, departure magenta)."""
import sys, os, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t41'); sys.path.insert(0, f'{N}/t38')
import eval41 as E
SN = {0: 'none', 1: 'moving', 2: 'stopped', 3: 'cannot-tell', 4: 'not handled'}


_C = {}
def frame(outd, tag, i, path, truth=True, src=None):
    if (outd, tag) not in _C: _C.clear(); _C[(outd, tag)] = (dict(np.load(f'{outd}/{tag}.p1.npz')), dict(np.load(f'{outd}/{tag}.lab.npz')))
    p1, lb = _C[(outd, tag)]; H, W = int(lb['H']), int(lb['W'])
    st = int(lb['state'][i]); mt = {int(t): k for k, t in enumerate(lb['mt'])}
    if src is None: bgr = cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg')
    else: bgr = src.bgr(i)
    Tm = None; txt = f'{tag} f{i} {SN[st]} turn {lb["rate"][i]:.0f}'
    if truth and src is None:
        from truth38 import truth_v38
        Z = {k: v for k, v in np.load(f'{N}/t38/truth/{tag}.truth38.npz').items() if v.ndim}
        if Z['inview'][i] > 0: Tm = truth_v38(bgr, Z, i)[0]
        txt += f' d {Z["dist"][i]:.1f} v {Z["speed"][i]:.2f}'
    L = None
    if i in mt: L = cv2.resize(E.unpack(lb['mk'][mt[i]], H, W).astype(np.uint8), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    cue = (bgr * 0.35).astype(np.uint8)
    j = np.nonzero(p1['i'] == i)[0]
    if len(j):
        j = j[0]
        for k, col in (('dep', (255, 0, 255)), ('arr', (255, 0, 0)), ('light', (255, 255, 0)), ('amb', (0, 255, 255)), ('fg', (0, 0, 255))):
            m = cv2.resize(E.unpack(p1[k][j], H, W).astype(np.uint8), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            cue[m] = col
    E.draw(bgr, Tm, L, path, txt, cue)


if __name__ == '__main__':
    outd, tag = sys.argv[1], sys.argv[2]; od = f'{N}/t41/draw'
    fs = [int(x) for x in sys.argv[3:] if not x.startswith('--')]
    for f in fs: frame(outd, tag, f, f'{od}/dbg_{tag}_f{f}.jpg')
