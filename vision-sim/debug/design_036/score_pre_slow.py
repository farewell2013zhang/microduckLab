"""Score recorded runs (truth used here only). The user's rules (2026-11-07): scoring starts once the target
is wholly in the picture (its own outline, ignoring anything in front of it, not touching the border) and
has since moved SETTLE_PX against the background (in pixels, not frames: a fast thing is due at once);
after that, a frame counts whenever the target is wholly in the picture (coming back in, at once); frames
with it not wholly in the picture do not count. Out of the counted frames:
  locked        aimed within 3 deg of the target
  well outlined outline <= 25 % off the object and covering >= 60 % of it (with a target position)
  not object    outline more than 35 % off the object

  python debug/design_036/score.py data/seq036base [data/seq036loom ...]
"""

from __future__ import annotations

import glob
import json
import sys

import numpy as np

SETTLE_PX = 10.0  # px the target moves against the background, wholly in view, before scoring starts
WARM_UP = 4  # a run's first frames: the tracker has no earlier frames yet (the robot itself runs on); not scored


def project(K, cam_pos, cam_mat, X):
    """World point -> pixel (MuJoCo camera: +x right, +y up, looking along -z)."""
    c = cam_mat.T @ (np.asarray(X, float) - cam_pos)
    return np.array([K[0, 2] + K[0, 0] * c[0] / -c[2], K[1, 2] - K[1, 1] * c[1] / -c[2]])


def counted(alone: np.ndarray, rows: list[dict] | None = None, z=None) -> np.ndarray:
    inside = alone.any(axis=(1, 2)) & ~(alone[:, 0, :].any(1) | alone[:, -1, :].any(1) | alone[:, :, 0].any(1) | alone[:, :, -1].any(1))
    first = len(inside)
    if rows is not None and z is not None:
        K, P, M = z["K"], z["cam_pos"], z["cam_mat"].reshape(-1, 3, 3)
        moved = 0.0
        for i in range(len(inside)):
            if not inside[i]:
                moved = 0.0
                continue
            if i > 0 and inside[i - 1]:  # its own motion this frame, the camera held still (this frame's pose)
                moved += float(np.linalg.norm(project(K, P[i], M[i], rows[i]["true_pos"]) - project(K, P[i], M[i], rows[i - 1]["true_pos"])))
            if moved >= SETTLE_PX:
                first = i
                break
    use = inside.copy()
    use[:first] = False  # the first time: wholly in view and moved SETTLE_PX; coming back in: at once
    use[:WARM_UP] = False
    return use


def score(folder: str) -> dict[str, tuple]:
    out = {}
    for path in sorted(glob.glob(f"{folder}/*.jsonl")):
        name = path.split("/")[-1][:-6]
        rows = [json.loads(line) for line in open(path)]
        z = np.load(path[:-6] + ".npz")
        use = counted(z["target_alone"].astype(bool), rows, z)
        n = int(use.sum())
        locked = sum(1 for r, u in zip(rows, use) if u and r["state"] == "track" and r["u"] is not None and r["bearing_err_deg"] < 3.0)
        good = sum(1 for r, u in zip(rows, use) if u and r["mask_extra"] is not None and r["mask_extra"] <= 0.25 and r["mask_cover"] >= 0.6)
        wrong = sum(1 for r, u in zip(rows, use) if u and r["mask_extra"] is not None and r["mask_extra"] > 0.35)
        out[name] = (n, 100 * locked / max(n, 1), 100 * good / max(n, 1), wrong)
    return out


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        s = score(folder)
        print(folder)
        for name, (n, lk, good, wrong) in s.items():
            print(f"  {name:28s} counted {n:3d}  locked {lk:5.1f}  well outlined {good:5.1f}  not object {wrong}")
        v = list(s.values())
        print(f"  {'MEAN':28s} counted {sum(x[0] for x in v):4d} locked {np.mean([x[1] for x in v]):5.1f}  well outlined {np.mean([x[2] for x in v]):5.1f}  not object {sum(x[3] for x in v)}")
