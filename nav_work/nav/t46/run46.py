"""t46/run46.py TAG [clips]: per-frame ref46 detections on every frame needed by the evaluation (diag45 cases, 0.5 s windows + 1.0 s,
+-3 frames for temporal linking) or, with 'clips', the two user clips (s218 2600-2700, 7266-7366).
Out out/TAG.det46.pkl (resumable): {frame: dict(ms, regs=[dict(mask packbits half res, bbox, npx, fit, strong)], cand=[...])}."""
import sys, os, time, json, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t46')
import numpy as np
import ref46 as M
tag = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'eval'
OUT = f'{M.N}/t46/out'; os.makedirs(OUT, exist_ok=True)
fn = f'{OUT}/{tag}.det46.pkl' if mode == 'eval' else f'{OUT}/{tag}.clips46.pkl'
clip = M.Clip(tag)
T = clip.T
if mode == 'eval':
    cs = json.load(open(f'{M.N}/diag45/out/{tag}.cases45.json'))['cases']
    need = set()
    for c in cs:
        i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + 1.0 + 1e-6))
        if c['kind'] == 'fix': i1 = max(i1, c['i1'])
        need.update(range(max(0, i0 - 3), min(clip.n - 1, i1 + 3) + 1))
else:
    need = set(range(2600, 2701)) | set(range(7266, 7367))
need = sorted(need)
det = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else {}
print(tag, mode, 'frames', len(need), 'done', len(det), flush=True)
t_last = time.time()


def pack(g):
    return dict(m=np.packbits(g['mask']), bbox=g['bbox'], npx=g['npx'], fit={k: v for k, v in g['fit'].items()})


for n_, r in enumerate(need):
    if r in det: continue
    t0 = time.time()
    F, best, regs, mv = M.detect(clip, r)
    det[r] = dict(ms=(time.time() - t0) * 1000, regs=[pack(g) for g in regs], cand=[pack(g) for g in F['cand']])
    if time.time() - t_last > 120 or n_ == len(need) - 1:
        pickle.dump(det, open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn); t_last = time.time()
        print(tag, n_ + 1, '/', len(need), 'ms', round(det[r]['ms']), flush=True)
pickle.dump(det, open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn)
print('DONE', tag, len(det), flush=True)
