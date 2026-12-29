"""t34/gen34.py OUT SEED [SEED...]: design 055 T34 LONG (60 s) vision-sim test sequences for the static-object memory.
= vision-sim datagen.py (unchanged) + t33/datagen_t33.py patches (long still-camera stands 4-12 s, 4-8 never-moving look-alikes of the
movers) + T34 additions (own rngs [seed, 340..342], datagen's own draws unchanged):
  - T.DURATION = 60 s;
  - half of the stands keep the head FOLLOWING the target (trunk still, follower on), the other half hold / pan slowly (T33);
  - target time warp: path'(t) = path(tau(t)): 40 % of scenes LATE START (target still from t = 0 until 8-25 s), every scene 1-3 long
    pauses of 3-15 s, 30 % SLOW (tau slope 0.35 = the path's speed x 0.35); rival unchanged;
  - full-res segmentation of target / rival captured every frame (also while stopped), packed, in OUT/x34_sSEED.npz with the warped
    target / rival floor positions per frame and the schedule.
Seeds (all 'gen', all never used by Be7f training nor by any tracker tuning): 9150-9157 (photo textures, DG_PHOTO test images),
5150-5157 (T7t visual styles), 6150-6157 (T13c twin-like failure modes).
"""
import sys, os, json
from pathlib import Path
import numpy as np
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim'); sys.path.insert(0, str(VS))
os.environ.setdefault('DG_PHOTO', str(VS / 'data/photo_tex_test/img'))
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t33')
import datagen_t33 as D33   # applies the T33 patches to datagen
import mujoco
DG = D33.DG; T = D33.T
T.DURATION = float(os.environ.get('GEN34_DUR', '60'))
X = {}

# ---------------------------------------------------------------- stands: half follow the target
_plan0 = D33.plan_t33


def plan34(seed):
    segs, gait = _plan0(seed)
    r = np.random.default_rng([seed, 340])
    for s in segs:
        if s['stand'] and r.random() < 0.5: s['stand'] = False; s['follow'] = True
    return segs, gait


D33.plan_t33 = plan34


# ---------------------------------------------------------------- target time warp
def schedule(seed):
    r = np.random.default_rng([seed, 341]); dur = T.DURATION + 1
    late = float(r.uniform(8, 25)) if r.random() < 0.4 else 0.0
    slope = 0.35 if r.random() < 0.3 else 1.0
    pauses = []
    for _ in range(int(r.integers(1, 4))):
        a = float(r.uniform(late + 2, dur - 4)); pauses.append([a, a + float(r.uniform(3, 15))])
    pauses.sort(); mg = []
    for a, b in pauses:   # merge overlaps (tau must not run backwards)
        if mg and a <= mg[-1][1]: mg[-1][1] = max(mg[-1][1], b)
        else: mg.append([a, b])
    pauses = mg
    return dict(late=late, slope=slope, pauses=pauses)


def tau_fn(sc):
    def tau(t):
        if t <= sc['late']: return 0.0
        run = t - sc['late']
        for a, b in sc['pauses']:
            if t > a: run -= min(t, b) - a
        return max(run, 0.0) * sc['slope']
    return tau


_cap0 = D33._mover_capture


def _mover34(rng, files, target_rgb=None):
    first = len(D33.STATE['movers']) == 0
    m = _cap0(rng, files, target_rgb)
    if first:
        p0 = m['path']; tau = tau_fn(X['sched']); m['path'] = lambda t, p0=p0, tau=tau: p0(tau(t))
    return m


DG._mover_gen = _mover34
_scene33 = DG.scene


def _scene34(seed, tex):
    X['sched'] = schedule(seed)
    r = _scene33(seed, tex); X['g'] = r[1]; X['target'] = r[2]; X['rival'] = r[3]
    r[4]['t34'] = X['sched']
    return r


DG.scene = _scene34

# ---------------------------------------------------------------- segmentation capture (real renders kept)
_R = mujoco.Renderer


class CapRenderer:
    def __init__(self, model, height, width):
        self.r = _R(model, height=height, width=width); self.seg = False; self.scene = self.r.scene

    def enable_segmentation_rendering(self): self.seg = True; self.r.enable_segmentation_rendering()

    def disable_segmentation_rendering(self): self.seg = False; self.r.disable_segmentation_rendering()

    def update_scene(self, *a, **k): self.r.update_scene(*a, **k)

    def render(self):
        s = self.r.render()
        if self.seg:
            g = X['g']; sid = s[..., 0]
            X['cap'].append((np.packbits(sid == g['target']), np.packbits(sid == g['rival']) if g.get('rival') is not None else None, sid.shape))
        return s

    def __getattr__(self, k): return getattr(self.r, k)


DG.mujoco.Renderer = CapRenderer

if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    for a in sys.argv[2:]:
        seed = int(a); assert DG.is_gen(seed)
        if (out / f'x34_s{seed}.npz').exists(): continue
        X['cap'] = []
        arrays, info = DG.make(seed, out)
        n = len(arrays['rgb']); assert len(X['cap']) == n, (len(X['cap']), n)
        sh = X['cap'][0][2]
        tgt = np.stack([c[0] for c in X['cap']]); riv = np.stack([c[1] if c[1] is not None else np.packbits(np.zeros(sh, bool)) for c in X['cap']])
        fps = float(info.get('fps', DG.FPS))
        tp = np.array([X['target']['path'](f / fps) for f in range(n)], float)
        rp = np.array([X['rival']['path'](f / fps) for f in range(n)], float) if X['rival'] is not None else np.zeros((0, 2))
        np.savez_compressed(out / f'x34_s{seed}.npz', tgt=tgt, riv=riv, shape=np.array([n, sh[0], sh[1]]), tpos=tp, rpos=rp, fps=np.array(fps),
                            sched=np.array(json.dumps(X['sched'])))
        print(seed, 'frames', n, 'fps', fps, X['sched'], flush=True)
        try: DG.preview(arrays, out / f's{seed}_preview.png', frames=(0, n // 4, n // 2, 3 * n // 4, n - 1))
        except Exception as e: print('preview', e)
