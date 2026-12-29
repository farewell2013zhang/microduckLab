"""t58/truth58.py: truth source switch for the SCORERS only (never imported by detector runs). Env TRUTH=fix (default: t58/seg_fix, gap-filled
truth of T58 step 1) | old (t53/seg = the truth every earlier round used). SUF = '' for fix, '_old' for old (result file suffix).
patch(M) makes ref46.Clip read Z['npx'] (truth px per frame, used by the scorer's moving/miss rules) from the same truth file."""
import os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
TRUTH = os.environ.get('TRUTH', 'fix'); assert TRUTH in ('fix', 'old'), TRUTH
SEGDIR = f'{N}/t58/seg_fix' if TRUTH == 'fix' else f'{N}/t53/seg'; SUF = '' if TRUTH == 'fix' else '_old'
_cache = {}
def seg(tag):
    if tag not in _cache: _cache[tag] = dict(np.load(f'{SEGDIR}/{tag}.seg44.npz'))
    return dict(_cache[tag])
def patch(M):
    if getattr(M.Clip, '_t58', False): return
    ci = M.Clip.__init__
    def ci2(self, tag, *a, **k):
        ci(self, tag, *a, **k); self.Z = dict(self.Z); self.Z['npx'] = seg(tag)['npx']
    M.Clip.__init__ = ci2; M.Clip._t58 = True
