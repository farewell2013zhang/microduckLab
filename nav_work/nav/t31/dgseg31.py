"""t31/dgseg31.py SET SEED [SEED...]: re-run vision-sim datagen.make for a stored scene with the picture renders stubbed out (zeros), keeping
every random draw in the same order, and capture the full-res segmentation of the movers (target, rival) every frame - also while a mover is
stopped (datagen's label then calls it a still thing in T13c scenes). Checks the re-run against the stored scene (R_true, t_true, target_uv
identical; class-1 label pixels inside the captured mover pixels). Out: t31/seg/SET_sSEED.npz (tgt, riv packed bits, shape)."""
import sys, os, numpy as np
from pathlib import Path
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim'); sys.path.insert(0, str(VS))
os.environ.setdefault('DG_PHOTO', str(VS / 'data/photo_tex_test/img'))
import mujoco, datagen as DG, track_sim as T
T31 = Path('/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); SCR = T31 / 'dgtmp'

_R = mujoco.Renderer
CAP = []


class StubRenderer:
    def __init__(self, model, height, width):
        self.r = _R(model, height=height, width=width); self.seg = False; self.h, self.w = height, width; self.scene = self.r.scene

    def enable_segmentation_rendering(self): self.seg = True; self.r.enable_segmentation_rendering()

    def update_scene(self, *a, **k):
        if self.seg: self.r.update_scene(*a, **k)

    def render(self):
        if self.seg:
            s = self.r.render(); CAP.append(s[..., 0].copy()); return s
        return np.zeros((self.h, self.w, 3), np.uint8)


DG.mujoco.Renderer = StubRenderer
T.Head.rgb_sharp = lambda self: np.zeros((2 * T.HEIGHT, 2 * T.WIDTH, 3), np.uint8)
_scene = DG.scene; GEO = {}


def scene_spy(seed, tex):
    r = _scene(seed, tex); GEO['g'] = r[1]; return r


DG.scene = scene_spy


def one(sset, seed):
    out = T31 / 'seg' / f'{sset}_s{seed}.npz'
    if out.exists(): return
    CAP.clear(); SCR.mkdir(parents=True, exist_ok=True)
    arrays, info = DG.make(seed, SCR)
    z = np.load(VS / 'data' / sset / f's{seed}.npz'); g = GEO['g']
    for k in ('R_true', 't_true', 'target_uv'):
        a, b = np.asarray(arrays[k], float), np.asarray(z[k], float); fin = np.isfinite(a) & np.isfinite(b)
        assert a.shape == b.shape and np.allclose(a[fin], b[fin], atol=1e-6), (seed, k)
    S = np.stack(CAP); assert len(S) == len(z['rgb']), (len(S), len(z['rgb']))
    tgt = S == g['target']; riv = (S == g['rival']) if 'rival' in g and g.get('rival') is not None else np.zeros_like(tgt)
    lab1 = (z['label'] & 7) == 1; mvh = (tgt | riv)[:, ::2, ::2]
    miss = float((lab1 & ~mvh).sum() / max(lab1.sum(), 1))
    np.savez_compressed(out, tgt=np.packbits(tgt), riv=np.packbits(riv), shape=np.array(tgt.shape))
    os.remove(SCR / f's{seed}.npz')
    print(sset, seed, 'ok frames', len(S), 'label1 outside captured movers %.4f' % miss, flush=True)


if __name__ == '__main__':
    (T31 / 'seg').mkdir(exist_ok=True)
    for s in sys.argv[2:]: one(sys.argv[1], int(s))
