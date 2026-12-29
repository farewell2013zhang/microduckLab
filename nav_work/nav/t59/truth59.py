"""t59/truth59.py: truth source for the T59 SCORERS only (never imported by detector runs). Env TRUTH=fix (default) | old.
Twin T59 tags: fix = t59/seg_fix (T58 gap-fill method, seg59fix.py), old = t59/seg (plain 1 cm render). vision-sim tags (vs59*): t59/vsim/seg
for both (sim truth is exact per frame, nothing to fix). SUF = '' for fix, '_old' for old. patch(M): ref46.Clip Z['npx'] from the same truth."""
import os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'
TRUTH = os.environ.get('TRUTH', 'fix'); assert TRUTH in ('fix', 'old'), TRUTH
SUF = '' if TRUTH == 'fix' else '_old'
_cache = {}
def path(tag):
    if tag.startswith('vs59'): return f'{D}/vsim/seg/{tag}.seg44.npz'
    return f'{D}/seg_fix/{tag}.seg44.npz' if TRUTH == 'fix' else f'{D}/seg/{tag}.seg44.npz'
def seg(tag):
    if tag not in _cache: _cache[tag] = dict(np.load(path(tag)))
    return dict(_cache[tag])
def patch(M):
    if getattr(M.Clip, '_t59', False): return
    ci = M.Clip.__init__
    def ci2(self, tag, *a, **k):
        ci(self, tag, *a, **k); self.Z = dict(self.Z); self.Z['npx'] = seg(tag)['npx']
    M.Clip.__init__ = ci2; M.Clip._t59 = True
