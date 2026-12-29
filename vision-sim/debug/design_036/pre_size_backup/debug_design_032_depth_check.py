"""Design 032, step 1: is a monocular relative-depth network (Depth Anything V2 small) good enough on
these renders? Evaluation only: the true depth is re-rendered from the recorded state (head joints,
target position, walker size), never given to any algorithm.

Checks per frame:
  scale     the network gives relative inverse depth up to scale and shift: fitted to the true inverse
            depth on the frame (robust), then compared
  boundary  across the true target outline: is there a jump, how big against the true one, and where
            (offset of the steepest change from the true outline, px)
  layers    in the target's reflection / shadow on the floor: predicted depth vs the floor's true depth
            and vs the reflection's virtual (mirrored) depth

  python debug/design_032/depth_check.py world:frame [...]  -> debug/design_032/depth_<world>_f<k>.png
"""

import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'debug/design_029'))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import heldout as H  # noqa: E402
import track_sim as T  # noqa: E402
import object_check_v1 as V1  # noqa: E402

MODEL_DIR = Path.home() / ('MicroduckLab/models_cache/depth_anything_v2_base' if '--base' in sys.argv else 'MicroduckLab/models_cache/depth_anything_v2_small')
_net = {}
UPRIGHT = '--raw' not in sys.argv


def net_depth(rgb):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    if not _net:
        _net['p'] = AutoImageProcessor.from_pretrained(MODEL_DIR)
        _net['m'] = AutoModelForDepthEstimation.from_pretrained(MODEL_DIR).eval()
    # The camera is mounted a quarter turn (image right = world down). The network learnt depth from
    # upright photographs (ground at the bottom): give it the picture upright, turn the answer back.
    up = cv2.rotate(np.ascontiguousarray(rgb), cv2.ROTATE_90_CLOCKWISE) if UPRIGHT else rgb
    inp = _net['p'](images=up, return_tensors='pt')
    with torch.no_grad():
        out = _net['m'](**inp).predicted_depth[0].numpy()  # relative inverse depth (disparity-like)
    if UPRIGHT:
        out = cv2.rotate(cv2.resize(out, (360, 640), interpolation=cv2.INTER_CUBIC), cv2.ROTATE_90_COUNTERCLOCKWISE)
        return out
    return cv2.resize(out, (640, 360), interpolation=cv2.INTER_CUBIC)


def true_depth(world, k):
    path, edit, kind, rgba, size, change = H.WORLDS[world]
    m = T.build_model(rgba, edit)
    geom = H.set_target(m, kind, rgba, size)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key('STAND').qpos
    mujoco.mj_forward(m, d)
    head = T.Head(m, d)
    rec = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
    row = [json.loads(l) for l in open(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.jsonl')][k]
    for a, q in zip(head.qadr, rec['head_q'][k]):
        d.qpos[a] = q
    d.mocap_pos[0] = (5, 0, 0.2)
    d.mocap_pos[1] = row['true_pos']
    if change == 'walk':
        H.walking_shape(geom)(m, k / 15)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=360, width=640)
    r.enable_depth_rendering()
    r.update_scene(d, camera=head.cam)
    dep = r.render().copy()
    return dep, rec, geom


def main():
    out_dir = Path(__file__).parent
    for a in [x for x in sys.argv[1:] if not x.startswith('--')]:
        world, k = a.split(':')
        k = int(k)
        dep, rec, tg = true_depth(world, k)
        rgb = rec['noisy'][k]
        truth = (rec['seg_id'][k] == tg) & (rec['seg_type'][k] == 5)
        pred = net_depth(rgb)
        inv = 1.0 / np.maximum(dep, 1e-3)
        ok = np.isfinite(inv) & (dep < 50)
        # robust affine fit pred ~ a * inv + b
        A = np.stack([inv[ok], np.ones(ok.sum())], 1)
        c = np.linalg.lstsq(A, pred[ok], rcond=None)[0]
        for _ in range(3):
            r = pred[ok] - A @ c
            w = 1 / np.maximum(np.abs(r), np.median(np.abs(r)))
            c = np.linalg.lstsq(A * w[:, None], pred[ok] * w, rcond=None)[0]
        fit = (pred - c[1]) / c[0]  # predicted inverse depth in 1/m
        rel_err = np.median(np.abs(fit[ok] - inv[ok]) / inv[ok])
        # boundary: signed distance to the true outline, profile of predicted vs true inverse depth
        din = cv2.distanceTransform(truth.astype(np.uint8), cv2.DIST_L2, 3)
        dout = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, 3)
        sd = np.where(truth, -din, dout)
        prof_p, prof_t = [], []
        for s in range(-8, 9):
            sel = (sd >= s - 0.5) & (sd < s + 0.5)
            prof_p.append(np.median(fit[sel]) if sel.sum() > 5 else np.nan)
            prof_t.append(np.median(inv[sel]) if sel.sum() > 5 else np.nan)
        prof_p, prof_t = np.array(prof_p), np.array(prof_t)
        jump_t = prof_t[0] - prof_t[-1]
        jump_p = prof_p[0] - prof_p[-1]
        dp = -np.diff(prof_p)
        at = np.arange(-8, 8) + 0.5
        steep = at[int(np.nanargmax(dp))] if np.isfinite(dp).any() else np.nan
        # 10-90 % width of the predicted jump
        frac = (prof_p - prof_p[-1]) / (jump_p if abs(jump_p) > 1e-9 else 1)
        s_idx = np.arange(-8, 9)
        try:
            w10 = s_idx[np.nanargmin(np.abs(frac - 0.9))]
            w90 = s_idx[np.nanargmin(np.abs(frac - 0.1))]
            width = abs(w90 - w10)
        except ValueError:
            width = np.nan
        # layers: pixels changed by the target outside its own silhouette (shadow + reflection)
        eff = (np.abs(rec['clean'][k].astype(float) - rec['no_target'][k].astype(float)).max(2) > 6) & ~cv2.dilate(truth.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        lay = ''
        if eff.sum() > 30:
            lay = f' | target shadow/reflection px {eff.sum()}: predicted depth {1 / np.median(fit[eff]):.2f} m vs true (floor) {np.median(dep[eff]):.2f} m; target itself true {np.median(dep[truth]):.2f} m, predicted {1 / np.median(fit[truth]):.2f} m'
        print(f'{world} {k}: whole-frame median relative error of inverse depth {rel_err:.2f} | across the outline: true jump {jump_t:.2f} 1/m, predicted {jump_p:.2f} 1/m, steepest at {steep:+.1f} px from the true outline, 10-90% width {width} px{lay}', flush=True)
        vis = lambda z: cv2.applyColorMap(np.clip(255 * (z - np.percentile(z, 1)) / max(np.percentile(z, 99) - np.percentile(z, 1), 1e-6), 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        img = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), vis(np.clip(inv, 0, np.percentile(inv, 99.5))), vis(fit)])
        cs, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for o in (0, 640, 1280):
            cv2.drawContours(img, [c + np.array([o, 0]) for c in cs], -1, (255, 255, 255), 1)
        for o, t in ((0, 'image'), (640, 'true inverse depth (evaluation only)'), (1280, 'network (scale/shift fitted)')):
            cv2.putText(img, t, (o + 6, 18), 0, 0.5, (255, 255, 255), 1)
        cv2.imwrite(str(out_dir / f'depth_{world}_f{k}.png'), img)


if __name__ == '__main__':
    main()
