"""Milestone 1 of design 029b: record the 10 main-tracker runs as raw sequences with ground truth.

The current main tracker drives the head, exactly as samples/main_tracker (checked against its
summary.json). Per frame, besides what the tracker saw, extra renders give the truth the detector
check needs: no shadows, no floor reflections, light frozen (pulsing worlds), the target alone
(its hidden extent). The recorder draws no random numbers, so the run is the same as without it.

  python debug/design_029/record_runs.py [world:seed ...]      -> data/seq029/<world>_s<seed>.npz
"""

import json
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
import os  # noqa: E402
OUT = Path(os.environ['REC_OUT']) if os.environ.get('REC_OUT') else ROOT / 'data' / 'seq029'  # 036: held-out runs elsewhere


class Recorder:
    def __init__(self, model, target_geom, pulsing):
        self.m, self.tg, self.pulsing = model, target_geom, pulsing
        self.sharp = mujoco.Renderer(model, height=2 * T.HEIGHT, width=2 * T.WIDTH)
        self.seg = mujoco.Renderer(model, height=T.HEIGHT, width=T.WIDTH)
        self.seg.enable_segmentation_rendering()
        self.alone = mujoco.MjvOption()
        self.alone.geomgroup[:] = 0
        self.alone.geomgroup[5] = 1
        self.without = mujoco.MjvOption()  # default groups 0-2 shown, group 5 (the target, moved there) hidden
        self.f = {k: [] for k in ('noisy', 'clean', 'no_shadow', 'no_reflection', 'frozen_light', 'seg_id', 'seg_type',
                                  'target_alone', 'no_target', 'tracker_mask', 'has_tracker_mask', 'cam_pos', 'cam_mat', 'head_q',
                                  'gyro_rel', 'light_diffuse', 'joint_step', 'flow_R', 'flow_t', 'flow_cov', 'flow_used', 'flow_prior', 'sensor_normal', 'sensor_height', 'floor_prob')}
        self.inputs = {}
        self.rows = []

    def render(self, data, head, shadow=True, reflection=True):
        self.sharp.update_scene(data, camera=head.cam)
        self.sharp.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow
        self.sharp.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = reflection
        fine = self.sharp.render().astype(np.float32)
        # same image formation as the tracker's frame (track_sim: sharp render, INTER_AREA down)
        return cv2.resize(fine, (T.WIDTH, T.HEIGHT), interpolation=cv2.INTER_AREA).astype(np.uint8)

    def __call__(self, frame, model, data, head, noisy, rgb, rel, tracker_mask, row):
        f = self.f
        f['noisy'].append(noisy.copy())
        f['clean'].append(np.asarray(rgb, np.uint8).copy())
        f['no_shadow'].append(self.render(data, head, shadow=False))
        f['no_reflection'].append(self.render(data, head, reflection=False))
        if self.pulsing:
            keep = model.light_diffuse.copy()
            model.light_diffuse[:] = 0.55  # the pulse's mean (heldout.pulsing_light: 0.55 + 0.3 sin)
            f['frozen_light'].append(self.render(data, head))
            model.light_diffuse[:] = keep
        f['light_diffuse'].append(model.light_diffuse.copy())
        self.seg.update_scene(data, camera=head.cam)
        s = self.seg.render()
        f['seg_id'].append(s[..., 0].astype(np.int16))
        f['seg_type'].append(s[..., 1].astype(np.int8))
        group = int(model.geom_group[self.tg])
        model.geom_group[self.tg] = 5
        self.seg.update_scene(data, camera=head.cam, scene_option=self.alone)
        a = self.seg.render()
        model.geom_group[self.tg] = group
        f['target_alone'].append((a[..., 0] == self.tg) & (a[..., 1] == mujoco.mjtObj.mjOBJ_GEOM))
        # the scene without the target (its geom group hidden): clean minus this = everything the target
        # does to the picture - itself, its shadow, its reflection (the shadow-flag render is not a valid
        # control: switching shadows off darkens the whole floor in MuJoCo)
        model.geom_group[self.tg] = 5
        self.sharp.update_scene(data, camera=head.cam, scene_option=self.without)
        # the flags persist on the scene: switch shadows and reflections back on, as in 'clean'
        self.sharp.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        self.sharp.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = True
        fine = self.sharp.render().astype(np.float32)
        model.geom_group[self.tg] = group
        f['no_target'].append(cv2.resize(fine, (T.WIDTH, T.HEIGHT), interpolation=cv2.INTER_AREA).astype(np.uint8))
        has = tracker_mask is not None
        f['has_tracker_mask'].append(has)
        f['tracker_mask'].append((tracker_mask > 0) if has else np.zeros((T.HEIGHT, T.WIDTH), bool))
        f['cam_pos'].append(data.cam_xpos[head.cam].copy())
        f['cam_mat'].append(data.cam_xmat[head.cam].reshape(3, 3).copy())
        f['head_q'].append(np.array([data.qpos[a] for a in head.qadr]))
        f['gyro_rel'].append(np.asarray(rel, float).copy())
        for k, v in self.inputs.items():
            f[k].append(v)
        self.rows.append(row)
        self.K = head.K.copy()


def record(world, seed):
    path, edit, kind, rgba, size, change = H.WORLDS[world]
    model = T.build_model(rgba, edit)
    geom = H.set_target(model, kind, rgba, size)
    on_frame = H.pulsing_light if change is True else H.walking_shape(geom) if change == 'walk' else None
    rec = Recorder(model, geom, change is True)
    work = OUT / '_run'
    work.mkdir(parents=True, exist_ok=True)
    T.OUT = work
    result = T.run(path, float(os.environ.get('SIM_FPS', '15')), seed, False, model, v2=True, on_frame=on_frame, stem=f'{world}_s{seed}', recorder=rec)
    arrays = {k: np.stack(v) for k, v in rec.f.items() if v}
    np.savez_compressed(OUT / f'{world}_s{seed}.npz', K=rec.K, target_geom=geom, **arrays)
    (OUT / f'{world}_s{seed}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rec.rows))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[1:]] or RUNS
    ref = {(r['world'], r['seed']): r for r in json.load(open(ROOT / 'samples/main_tracker/summary.json'))}
    for world, seed in runs:
        r = record(world, seed)
        old = ref.get((world, seed))
        same = old is not None and all(old[k] == r.get(k) for k in ('locked_pct', 'well_outlined_pct', 'not_object_frames'))
        print(json.dumps({'world': world, 'seed': seed, 'locked_pct': r.get('locked_pct'),
                          'well_outlined_pct': r.get('well_outlined_pct'), 'not_object_frames': r.get('not_object_frames'),
                          'matches_summary': same}), flush=True)


if __name__ == '__main__':
    main()
