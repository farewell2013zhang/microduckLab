"""Record the 10 worlds with the head held still (camera does not move): the target follows its usual
path, the head stays at its home pose. Same image formation as track_sim (2x render averaged down,
pixel noise 3 grey levels, uint8). Truth and controls for evaluation only.

  python debug/design_030/record_static.py [world:seed ...]  -> data/seq030/<world>_s<seed>.npz
"""

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import heldout as H  # noqa: E402
import track_sim as T  # noqa: E402

RUNS = [('carpet_rolling', 300), ('pulsing_light_circle', 300), ('stop_and_go', 300), ('wood_fast', 300),
        ('wood_circle', 300), ('tile_approach', 301), ('walker_on_wood', 300), ('plain_crossing', 300),
        ('tile_fast', 301), ('pulsing_light_wood', 300)]
OUT = ROOT / 'data' / 'seq030'
FPS = 15


def record(world, seed):
    path, edit, kind, rgba, size, change = H.WORLDS[world]
    m = T.build_model(rgba, edit)
    tg = H.set_target(m, kind, rgba, size)
    on_frame = H.pulsing_light if change is True else H.walking_shape(tg) if change == 'walk' else None
    d = mujoco.MjData(m)
    d.qpos[:] = m.key('STAND').qpos
    mujoco.mj_forward(m, d)
    head = T.Head(m, d)
    mujoco.mj_forward(m, d)
    sharp = mujoco.Renderer(m, height=2 * T.HEIGHT, width=2 * T.WIDTH)
    seg = mujoco.Renderer(m, height=T.HEIGHT, width=T.WIDTH)
    seg.enable_segmentation_rendering()
    without = mujoco.MjvOption()
    rng = np.random.default_rng(seed)
    scen = T.SCENARIOS[path]
    f = {k: [] for k in ('noisy', 'clean', 'no_target', 'seg_id', 'seg_type', 'true_pos')}

    def render(opt=None, reflection=True):
        if opt is None:
            sharp.update_scene(d, camera=head.cam)
        else:
            sharp.update_scene(d, camera=head.cam, scene_option=opt)
        sharp.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        sharp.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = reflection
        fine = sharp.render().astype(np.float32)
        return cv2.resize(fine, (T.WIDTH, T.HEIGHT), interpolation=cv2.INTER_AREA)

    for frame in range(int(T.DURATION * FPS)):
        t = frame / FPS
        d.mocap_pos[0] = (5, 0, 0.2)
        d.mocap_pos[1] = scen(t)
        if on_frame is not None:
            on_frame(m, t)
        mujoco.mj_forward(m, d)
        clean = render()
        noisy = np.clip(clean + rng.normal(0, T.PIXEL_NOISE, clean.shape), 0, 255).astype(np.uint8)
        f['noisy'].append(noisy)
        f['clean'].append(clean.astype(np.uint8))
        group = int(m.geom_group[tg])
        m.geom_group[tg] = 5
        f['no_target'].append(render(without).astype(np.uint8))
        m.geom_group[tg] = group
        seg.update_scene(d, camera=head.cam)
        s = seg.render()
        f['seg_id'].append(s[..., 0].astype(np.int16))
        f['seg_type'].append(s[..., 1].astype(np.int8))
        f['true_pos'].append(np.array(scen(t)))
    np.savez_compressed(OUT / f'{world}_s{seed}.npz', K=head.K, target_geom=tg, **{k: np.stack(v) for k, v in f.items()})
    vis = [((sid == tg) & (st == 5)).sum() for sid, st in zip(f['seg_id'], f['seg_type'])]
    print(world, seed, 'frames with the target visible:', sum(v > 50 for v in vis), 'of', len(vis), flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[1:]] or RUNS
    for w, s in runs:
        record(w, s)
