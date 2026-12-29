"""Milestone 1, step 0 (029b review): measure each physical effect in the recorded truth before
any detector logic, from the control renders. Noise-free images (clean) are used, so every
difference is the effect itself.

  reflection = clean - no_reflection   (additive if never negative; blended if it can darken)
  shadow     = clean / no_shadow       (one colour ratio or not)
  saturation = channels at 255 in the clean render, per object
  pulse      = clean / frozen_light    (one scalar per surface or not: spread across a surface)
  floor warp = current floor vs previous floor carried by the true camera motion and the floor
               plane: what is left is resampling + view-dependent light (specular)

  python debug/design_029/measure_effects.py  -> debug/design_029/effects.txt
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

GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)


def names_of(world):
    path, edit, kind, rgba, size, change = H.WORLDS[world]
    m = T.build_model(rgba, edit)
    tg = H.set_target(m, kind, rgba, size)
    out = {}
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom{g}'
        out[g] = ('TARGET ' if g == tg else '') + nm + ('(plane)' if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE else '')
    planes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    return out, planes, {g: float(m.geom_pos[g][2]) for g in planes}


def floor_warp(prev, K, cp, Rp, cn, Rn, z):
    """Sample prev at where each current pixel's floor point (plane at height z) was seen."""
    h, w = prev.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    ray = np.stack([x, -y, -np.ones_like(x)], -1) @ Rn.T  # camera (MuJoCo axes) -> world
    t = (z - cn[2]) / np.where(np.abs(ray[..., 2]) > 1e-9, ray[..., 2], np.nan)
    X = cn + ray * t[..., None]
    pc = (X - cp) @ Rp  # world -> previous camera
    ok = (t > 0) & (pc[..., 2] < 0)
    up = K[0, 2] + K[0, 0] * pc[..., 0] / -pc[..., 2]
    vp = K[1, 2] - K[1, 1] * pc[..., 1] / -pc[..., 2]
    mapx, mapy = np.where(ok, up, -1).astype(np.float32), np.where(ok, vp, -1).astype(np.float32)
    out = cv2.remap(prev.astype(np.float32), mapx, mapy, cv2.INTER_LINEAR, borderValue=-1)
    inside = ok & (up >= 0) & (up <= w - 1) & (vp >= 0) & (vp <= h - 1)
    return out, inside


def main():
    lines = []
    say = lambda s='': (lines.append(s), print(s, flush=True))
    for f in sorted((ROOT / 'data/seq029').glob('*.npz')):
        world = f.stem.rsplit('_s', 1)[0]
        d = np.load(f)
        names, planes, plane_z = names_of(world)
        clean = d['clean'].astype(np.float32)
        sid, sty = d['seg_id'], d['seg_type']
        frames = range(5, clean.shape[0], 10)
        say(f'=== {f.stem}   (frames {frames.start}..{frames.stop - 1} step 10; planes {[names[g] for g in planes]})')
        # reflection
        R = clean - d['no_reflection'].astype(np.float32)
        S = clean - d['no_shadow'].astype(np.float32)
        rows = {}
        for k in frames:
            for g in np.unique(sid[k][sty[k] == GEOM]):
                m = (sid[k] == g) & (sty[k] == GEOM)
                r = rows.setdefault(int(g), dict(px=0, refl_pos=0, refl_neg=0, refl_max=0, shad_px=0, sat=0, ratio=[]))
                r['px'] += int(m.sum())
                rr = R[k][m].max(1)
                rn = R[k][m].min(1)
                r['refl_pos'] += int((rr > 2).sum())
                r['refl_neg'] += int((rn < -2).sum())
                r['refl_max'] = max(r['refl_max'], float(np.abs(R[k][m]).max()))
                sh = S[k][m].mean(1) < -2
                r['shad_px'] += int(sh.sum())
                if sh.sum() > 20:
                    ns = d['no_shadow'][k][m][sh].astype(np.float32) + 0.5
                    r['ratio'].append(np.median((clean[k][m][sh] + 0.5) / ns, 0))
                r['sat'] += int((d['clean'][k][m] == 255).any(1).sum())
        say('  object                       px/frame  reflection: >+2 px  <-2 px  max | shadow px   shadow colour ratio (r,g,b) | saturated px')
        n = len(frames)
        for g, r in sorted(rows.items(), key=lambda t: -t[1]['px']):
            ratio = np.median(r['ratio'], 0).round(2).tolist() if r['ratio'] else '-'
            say(f"  {names[g][:28]:28s} {r['px'] // n:8d}  {r['refl_pos'] // n:12d} {r['refl_neg'] // n:7d} {r['refl_max']:5.0f} | {r['shad_px'] // n:9d}   {str(ratio):28s} | {r['sat'] // n}")
        # pulse
        if 'frozen_light' in d.files:
            Fz = d['frozen_light'].astype(np.float32)
            say('  pulse: clean/frozen per object, frame: median [IQR across the surface]')
            for k in range(5, clean.shape[0], 30):
                parts = []
                for g in np.unique(sid[k][sty[k] == GEOM]):
                    m = (sid[k] == g) & (sty[k] == GEOM) & (Fz[k].mean(2) > 8)
                    if m.sum() < 50:
                        continue
                    q = (clean[k][m].mean(1) + 0.5) / (Fz[k][m].mean(1) + 0.5)
                    a, b, c = np.percentile(q, [25, 50, 75])
                    parts.append(f'{names[g][:14]} {b:.2f}[{a:.2f}-{c:.2f}]')
                say(f'    f{k:3d} light {float(d["light_diffuse"][k].ravel()[0]):.2f}: ' + '  '.join(parts))
        # floor warp residual (camera motion + plane), on reflection-free renders, pixels free of
        # moving shadow and of any non-floor object in both frames
        nr = d['no_reflection'].astype(np.float32)
        for g in planes:
            res = []
            for k in frames:
                if k == 0:
                    continue
                cur_f = (sid[k] == g) & (sty[k] == GEOM)
                pw, inside = floor_warp(nr[k - 1], d['K'], d['cam_pos'][k - 1], d['cam_mat'][k - 1], d['cam_pos'][k], d['cam_mat'][k], plane_z[g])
                prev_f, _ = floor_warp(((sid[k - 1] == g) & (sty[k - 1] == GEOM)).astype(np.float32), d['K'], d['cam_pos'][k - 1], d['cam_mat'][k - 1], d['cam_pos'][k], d['cam_mat'][k], plane_z[g])
                shad_prev, _ = floor_warp(np.abs(S[k - 1]).max(2), d['K'], d['cam_pos'][k - 1], d['cam_mat'][k - 1], d['cam_pos'][k], d['cam_mat'][k], plane_z[g])
                still = (np.abs(S[k]).max(2) < 1) & (np.abs(shad_prev) < 1)
                use = cur_f & inside & (prev_f > 0.99) & still
                if use.sum() < 100:
                    continue
                e = (nr[k] - pw)[use]
                gy, gx = np.gradient(nr[k].mean(2))
                gm = np.hypot(gx, gy)[use]
                res.append((float(np.sqrt((e ** 2).mean())), float(np.abs(e).max()), float(np.sqrt((e[gm < 2] ** 2).mean())) if (gm < 2).sum() > 50 else np.nan, int(use.sum()),
                            float(np.linalg.norm(d['cam_pos'][k] - d['cam_pos'][k - 1]) * 1000)))
            if res:
                a = np.array(res)
                say(f'  floor {names[g]} warp residual (noise-free): rms median {np.median(a[:, 0]):.2f} max-rms {a[:, 0].max():.2f}  |e| max {a[:, 1].max():.0f}  rms where flat {np.nanmedian(a[:, 2]):.2f}   camera moved {np.median(a[:, 4]):.1f} mm/frame (median)')
        say()
    (Path(__file__).parent / 'effects.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
