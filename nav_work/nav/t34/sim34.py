"""t34/sim34.py: adds the T34 LONG domain ('long', 60 s sequences made by t34/gen34.py in t34/simlong) to t31/sim31 (patches the module;
the other domains are unchanged). Truth for 'long': mover pixels from the captured full-res segmentation (x34_sSEED.npz), target speed
from the stored (time-warped) target path, hidden extent as sim31's datagen branch. long_info(seq) -> schedule (late start, slow, pauses)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31')
import sim31
import os
LD = Path(os.environ.get('T34_LD', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/simlong'))
sim31.DOMAINS['long'] = [('datagen', 'long34')]
_path0, _seqs0, _truth0 = sim31._path, sim31.seqs, sim31.truth


def seqs(domain):
    if domain != 'long': return _seqs0(domain)
    return [f'long/long34/{p.stem}' for p in sorted(LD.glob('s*.npz')) if (LD / f'x34_{p.stem}.npz').exists()]


def _path(seq):
    dom, d, name = seq.split('/')
    if d == 'long34': return LD / f'{name}.npz', 'datagen'
    return _path0(seq)


def long_info(seq):
    x = np.load(LD / f"x34_{seq.split('/')[-1]}.npz"); return json.loads(str(x['sched']))


def truth(seq):
    if not seq.startswith('long/'): return _truth0(seq)
    p, _ = _path(seq); z = np.load(p); x = np.load(LD / f'x34_{p.stem}.npz')
    sh = tuple(int(v) for v in x['shape']); n = sh[0]
    un = lambda k: np.unpackbits(x[k], axis=1)[:, :sh[1] * sh[2]].reshape(sh).astype(bool)
    mv = un('tgt') | un('riv'); half = mv[:, ::2, ::2]; fps = float(x['fps'])
    assert n == len(z['rgb'])
    P = x['tpos']; speed = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1) * fps]; speed = np.minimum(speed, 3.0)
    tuv = z['target_uv'] * 2.0
    ext = np.full((n, 4), np.nan); last = None
    for i in range(n):
        ys, xs = np.nonzero(half[i])
        if len(xs) >= 10:
            last = (2 * (xs.max() - xs.min() + 1), 2 * (ys.max() - ys.min() + 1)); cx, cy = 2 * xs.mean(), 2 * ys.mean()
        elif last is not None and np.all(np.isfinite(tuv[i])):
            cx, cy = tuv[i]
        else: continue
        ext[i] = cx - last[0] / 2, cy - last[1] / 2, cx + last[0] / 2, cy + last[1] / 2
    still = np.zeros(n); c = 0
    for i in range(n):
        c = c + 1 if speed[i] <= 0.1 else 0; still[i] = c / fps
    return dict(mv=mv, ext=ext, speed=speed, still_s=still, unk=np.zeros(n, bool), fps=fps, n=n)


sim31.seqs, sim31._path, sim31.truth = seqs, _path, truth
