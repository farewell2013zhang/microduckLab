"""Design 045 diagnosis: where the net (Bb) calls still pixels 'moving', on the 40 evaluation runs (never trained on).
Categories of still pixels (from the recorded truth renders):
  edge_near / edge_far  still things' pixels within 3 px of their outline, within 15 px of a mover / farther
  obj_in     the rest of still things
  reflection floor pixels where the render differs from the render without reflections (> LIGHT_DIFF) - still
             things' reflections mostly (the movers' own are excluded: pixels that also change without the target)
  floor      other floor pixels;   sky   seg nothing
Per category: share called moving (calibrated argmax, as the tracker), overall and by the camera's turn this frame
(gyro_rel angle, deg/frame: < 1, 1-3, > 3).  The floor geom: the commonest geom on the picture's bottom rows.
python debug/design_045/false_moving.py [SET ...]   (seq held real)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import datagen as DG  # noqa: E402
import motion_net as MN  # noqa: E402

SETS = {"seq": "data/seq039bTF", "held": "data/held039bTF", "real": "data/spd_realU"}
CATS = ["edge_near", "edge_far", "obj_in", "reflection", "floor", "sky"]
BINS = [(0, 1), (1, 3), (3, 99)]


def main():
    r = MN.Runner("Bb")
    tot = {(c, b): [0, 0] for c in CATS for b in range(3)}
    per_run = []
    for k in (sys.argv[1:] or list(SETS)):
        for p in sorted((ROOT / SETS[k]).glob("*.npz")):
            z = np.load(p)
            noisy, seg_id, seg_t, clean, nore, notg = (z[a] for a in ("noisy", "seg_id", "seg_type", "clean", "no_reflection", "no_target"))
            tg = int(z["target_geom"])
            movers = [tg, tg - 1] if "rival" in p.stem else [tg]
            bottom = seg_id[0, -40:][seg_t[0, -40:] == 5]
            floor_id = int(np.bincount(bottom.ravel()).argmax()) if bottom.size else -1
            run = {c: [0, 0] for c in CATS}
            for f in range(1, len(noisy), 3):
                o = r(noisy[f], noisy[f - 1], z["gyro_rel"][f], z["joint_step"][f], z["sensor_normal"][f - 1], z["sensor_height"][f - 1], z["K"])
                m = o["mask"]
                geom = seg_t[f] == 5
                mov = geom & np.isin(seg_id[f], movers)
                floor = geom & (seg_id[f] == floor_id)
                obj = geom & ~mov & ~floor
                edge = obj & (cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8)) > 0)
                d_ref = np.abs(clean[f].astype(np.int16) - nore[f].astype(np.int16)).max(-1) > DG.LIGHT_DIFF
                d_tg = np.abs(clean[f].astype(np.int16) - notg[f].astype(np.int16)).max(-1) > DG.LIGHT_DIFF
                refl = floor & d_ref & ~d_tg
                near = cv2.dilate(mov.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0  # within 15 px of a mover
                cats = {"edge_near": edge & near, "edge_far": edge & ~near, "obj_in": obj & ~edge, "reflection": refl, "floor": floor & ~refl, "sky": ~geom}
                ang = np.degrees(np.arccos(np.clip((np.trace(z["gyro_rel"][f]) - 1) / 2, -1, 1)))
                b = 0 if ang < 1 else 1 if ang < 3 else 2
                for c, sel in cats.items():
                    n, fp = int(sel.sum()), int((sel & m).sum())
                    tot[(c, b)][0] += fp
                    tot[(c, b)][1] += n
                    run[c][0] += fp
                    run[c][1] += n
            row = {c: run[c][0] / max(run[c][1], 1) for c in CATS}
            per_run.append((k, p.stem, row))
            print(k, p.stem, " ".join(f"{c} {100 * v:.2f}%" for c, v in row.items()), flush=True)
    print("\nshare called moving (%), by camera turn this frame (deg/frame); pixel counts in brackets")
    for c in CATS:
        cells = []
        for b, (lo, hi) in enumerate(BINS):
            fp, n = tot[(c, b)]
            cells.append(f"{lo}-{hi}: {100 * fp / max(n, 1):6.2f} ({n})")
        fp, n = sum(tot[(c, b)][0] for b in range(3)), sum(tot[(c, b)][1] for b in range(3))
        print(f"{c:11s} all {100 * fp / max(n, 1):6.2f}   " + "   ".join(cells))


if __name__ == "__main__":
    main()
