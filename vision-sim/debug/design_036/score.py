"""Score recorded runs (truth used here only). The user's rules (2026-11-07): scoring starts once the target
is wholly in the picture (its own outline, ignoring anything in front of it, not touching the border) and
has since moved SETTLE_PX against the background (in pixels, not frames: a fast thing is due at once);
after that, a frame counts whenever the target is wholly in the picture (coming back in, at once); frames
with it not wholly in the picture do not count. Out of the counted frames:
  locked        aimed within 3 deg of the target
  well outlined outline <= 25 % off the object and covering >= 60 % of it (with a target position)
  not object    outline more than 35 % off the object

Slow motion (the user's rule, 2026-11-09; --slow): the target's own motion each frame (its shift with the camera
held at this frame's pose, plus its growth as the change of its outline's radius) of 1 px or less counts as
stopped. Frames within 3 s (45 frames) of its last faster frame are scored as usual (the hold must keep it);
later ones are left out of the main score and reported apart, slow motion not being the point.

  python debug/design_036/score.py [--slow] data/seq036base [data/seq036loom ...]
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


SLOW_PX = float(__import__("os").environ.get("STILL_PX", "1.0"))  # the user's x: moving this little a frame is stopped (default 1)
HOLD = 45  # 3 s at 15 Hz


def slow_after_hold(alone: np.ndarray, rows: list[dict], z) -> np.ndarray:
    """Frames where the target has moved SLOW_PX a frame or less for more than HOLD frames."""
    K, P, M = z["K"], z["cam_pos"], z["cam_mat"].reshape(-1, 3, 3)
    n = len(rows)
    out = np.zeros(n, bool)
    since = 0
    for i in range(1, n):
        if not (alone[i].any() and alone[i - 1].any()):
            since += 1
            out[i] = since > HOLD
            continue
        shift = np.linalg.norm(project(K, P[i], M[i], rows[i]["true_pos"]) - project(K, P[i], M[i], rows[i - 1]["true_pos"]))
        grow = abs(np.sqrt(alone[i].sum() / np.pi) - np.sqrt(alone[i - 1].sum() / np.pi))
        if np.hypot(shift, grow) > SLOW_PX:
            since = 0
        else:
            since += 1
        out[i] = since > HOLD
    return out


SLOW = False


def score(folder: str) -> dict[str, tuple]:
    out = {}
    for path in sorted(glob.glob(f"{folder}/*.jsonl")):
        name = path.split("/")[-1][:-6]
        rows = [json.loads(line) for line in open(path)]
        z = np.load(path[:-6] + ".npz")
        alone = z["target_alone"].astype(bool)
        use = counted(alone, rows, z)
        if SLOW:
            late = slow_after_hold(alone, rows, z)
            s_use = use & late
            s_n = int(s_use.sum())
            s_lk = sum(1 for r, u in zip(rows, s_use) if u and r["state"] == "track" and r["u"] is not None and r["bearing_err_deg"] < 3.0)
            s_good = sum(1 for r, u in zip(rows, s_use) if u and r["mask_extra"] is not None and r["mask_extra"] <= 0.25 and r["mask_cover"] >= 0.6)
            SLOW_OUT[name] = (s_n, 100 * s_lk / max(s_n, 1), 100 * s_good / max(s_n, 1))
            use = use & ~late
        n = int(use.sum())
        locked = sum(1 for r, u in zip(rows, use) if u and r["state"] == "track" and r["u"] is not None and r["bearing_err_deg"] < 3.0)
        good = sum(1 for r, u in zip(rows, use) if u and r["mask_extra"] is not None and r["mask_extra"] <= 0.25 and r["mask_cover"] >= 0.6)
        wrong = sum(1 for r, u in zip(rows, use) if u and r["mask_extra"] is not None and r["mask_extra"] > 0.35)
        out[name] = (n, 100 * locked / max(n, 1), 100 * good / max(n, 1), wrong)
    return out


SLOW_OUT: dict = {}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--slow":
        SLOW = True
        args = args[1:]
        print(f"main score without frames slow (<= {SLOW_PX} px a frame) for more than 3 s; those apart")
    for folder in args:
        SLOW_OUT.clear()
        s = score(folder)
        print(folder)
        for name, (n, lk, good, wrong) in s.items():
            print(f"  {name:28s} counted {n:3d}  locked {lk:5.1f}  well outlined {good:5.1f}  not object {wrong}")
        v = list(s.values())
        print(f"  {'MEAN':28s} counted {sum(x[0] for x in v):4d} locked {np.mean([x[1] for x in v]):5.1f}  well outlined {np.mean([x[2] for x in v]):5.1f}  not object {sum(x[3] for x in v)}")
        if SLOW:
            for name, (sn, sl, sg) in SLOW_OUT.items():
                if sn:
                    print(f"    slow {name:23s} frames {sn:3d}  locked {sl:5.1f}  well outlined {sg:5.1f}")
