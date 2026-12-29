"""t61b/common61b.py: shared helpers (clip by set, ALL-run S3 / S4 objects with masks, rotation warp)."""
import sys, os, glob, pickle, re, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D61 = f'{N}/t61'; D = f'{N}/t61b'
for p in (f'{N}/seg44', f'{N}/t53/e51', f'{N}/t58', D61, D): 
    if p not in sys.path: sys.path.append(p)
import numpy as np, cv2
import ref46 as M, render44 as R4
H, W = M.H, M.W
ROOTS = dict(fresh59=f'{N}/t59/root', sim=f'{N}/t59/root', yard61=f'{D61}/root', t60=f'{N}/t60/root', twin=None)
ALLCFG = 'NEW+S1+S2+S3+S4+OVX=0'
KF0, KH0 = M.KF.copy(), M.KH.copy()
def setroot(st, tag):
    rt = ROOTS.get(st, None) if st in ROOTS else ROOTS.get(st.split('_')[0])
    if st.startswith('dY'): rt = ROOTS['t60']
    if st.startswith('dP'): rt = None
    if rt: M.N = rt; M.RUNS = f'{rt}/t53/runs'; R4.RUNS = f'{rt}/t34/runs'
    else: M.N = N; M.RUNS = f'{N}/t53/runs'; R4.RUNS = f'{N}/t34/runs'
    p = f'{N}/t59/vsim/K/{tag}.json'
    if st in ('fresh59', 'sim') and os.path.exists(p):
        KF = np.array(json.load(open(p))['K'], float); KH = KF.copy(); KH[:2] /= M.S2
        KH[0, 2] = (KF[0, 2] + 0.5) / M.S2 - 0.5; KH[1, 2] = (KF[1, 2] + 0.5) / M.S2 - 0.5
    else: KF, KH = KF0, KH0
    M.KF = KF.copy(); M.KH = KH.copy()
def clip_of(st, tag):
    setroot(st, tag); return M.Clip(tag)
def up(p): return np.unpackbits(p)[:H * W].reshape(H, W).astype(bool)
def alldir(st): return os.environ['ALLDIR'] if os.environ.get('ALLDIR') else f'{D61}/out/sets/{st}/{ALLCFG}' if not st.startswith('d') else f'{D}/out/sets/{st}/{ALLCFG}'
def chunk_files(st, tag): return sorted(glob.glob(f'{alldir(st)}/{tag}_*.pkl'))
def objsrc(A):
    src = {}
    for l in A['logs']:
        m = re.match(r'(S3|S4) object (\d+):', l)
        if m: src[int(m.group(2))] = m.group(1)
    return src
def extra_objects(st, tag, fr):
    for fn in chunk_files(st, tag):
        A = pickle.load(open(fn, 'rb'))
        if A['a'] <= fr <= A['b']:
            src = objsrc(A); out = {}
            for f, v in A['frames'].items():
                for oi, p in v:
                    if oi in src: out.setdefault(oi, (src[oi], {}))[1][f] = up(p)
            return out
    return {}
def warp(clip, m, f, g):
    R_, _ = clip.rel(f, g); Hm = M.KH @ R_ @ np.linalg.inv(M.KH)
    return cv2.warpPerspective(m.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
