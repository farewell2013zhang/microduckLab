"""compare3.py TAG: compare2 with the user's lock rule of 2026-11-19: a lock on any part of the moving object counts.

- part-lock: the tracker's point within 3 px of the target's visible pixels (or the rival's), wherever on it - a lock
  on a corner is a lock; the outline is reported, not an adoption criterion.
- off-object frames (all frames): tracking with the point on neither the target nor the rival.
- compare2's columns kept (lock = bearing to the centre < 3 deg).

compare2's notes:

- A frame counts for lock / outline only when the target's own motion, in px per 15 fps frame, is within the
  tracker's present limits: beyond STILL_PX (1 px/frame) and within LK's reach (30 px/frame) - in view or not (a lost
  target looked away from still counts). Its own motion: across the line of sight and its growth (the outline
  outwards), combined as hypot (as the baseline's "loom"); see own_motion.
- rival worlds: both balls are movers; a frame counts while the target is within the limits or the rival is in view
  (its own motion is not recorded: taken as within the limits while seen - an approximation); a lock on the rival (the
  tracker's point on it) counts as locked, its outline scored against the rival's visible mask - not switching from
  a correctly locked slower mover is not a failure; switching late is not a failure.
- not-object frames (the tracker's mask mostly off the target and off the rival) and wrong-direction frames are counted
  on all frames: a wrong lock is wrong whatever the target does.
"""
import json, sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[3] / "data"
REF = {"seq": "seq039bTF", "held": "held039bTF", "real": "spd_realU"}
LO, HI = 1.0, 30.0  # px per 15 fps frame
GEOM = 5


def own_motion(z, R):
    """per frame: the target's own motion in px per 15 fps frame as a camera at the robot's camera position looking at it
    would see it, whatever the head does (else losing the target and looking away would take frames out of the score):
    across the line of sight f |dp_perp| / range, growth (f Rad / range) (range before / range now - 1), Rad the target's
    size in metres (median over the frames it shows, from its silhouette's area); nan where unknown."""
    K, cp = z["K"], z["cam_pos"]
    f = K[0, 0]
    alone = z["target_alone"]
    t = np.array([r["t"] for r in R])
    fps = 1.0 / np.median(np.diff(t))
    rad = []
    for i, r in enumerate(R):
        n = np.count_nonzero(alone[i])
        if r["true_pos"] is not None and n > 20:
            rad.append(np.sqrt(n / np.pi) * np.linalg.norm(np.asarray(r["true_pos"]) - cp[i]) / f)
    Rad = float(np.median(rad)) if rad else np.nan
    out = np.full(len(R), np.nan)
    for i in range(1, len(R)):
        a, b = R[i - 1]["true_pos"], R[i]["true_pos"]
        if a is None or b is None:
            continue
        ra, rb = np.asarray(a, float) - cp[i], np.asarray(b, float) - cp[i]
        da, db = np.linalg.norm(ra), np.linalg.norm(rb)
        d = rb - ra
        u = rb / db
        across = f * np.linalg.norm(d - np.dot(d, u) * u) / db
        grow = f * Rad / db * (da / db - 1.0)
        out[i] = np.hypot(across, grow) * fps / 15.0
    return out


def score(jl):
    R = [json.loads(l) for l in open(jl)]
    z = np.load(jl.with_suffix(".npz"))
    own = own_motion(z, R)
    rival = "rival" in jl.stem
    tg = int(z["target_geom"])
    seg_id, seg_t = z["seg_id"], z["seg_type"]
    S_id, S_t = seg_id, seg_t
    tmask, has = (z["tracker_mask"], z["has_tracker_mask"]) if rival else (None, None)

    def rival_mask(i):
        return (seg_t[i] == GEOM) & (seg_id[i] == tg - 1)

    def on_rival(i, r):
        if not rival or r["u"] is None:
            return False
        h, w = seg_id.shape[1:]
        u, v = int(np.clip(r["u"], 0, w - 1)), int(np.clip(r["v"], 0, h - 1))
        y0, y1, x0, x1 = max(0, v - 3), v + 4, max(0, u - 3), u + 4
        return bool(((seg_t[i, y0:y1, x0:x1] == GEOM) & (seg_id[i, y0:y1, x0:x1] == tg - 1)).any())

    def on_target(i, r):
        if r["u"] is None:
            return False
        h, w = S_id.shape[1:]
        u, v = int(np.clip(r["u"], 0, w - 1)), int(np.clip(r["v"], 0, h - 1))
        y0, y1, x0, x1 = max(0, v - 3), v + 4, max(0, u - 3), u + 4
        return bool(((S_t[i, y0:y1, x0:x1] == GEOM) & (S_id[i, y0:y1, x0:x1] == tg)).any())

    inc = [i for i in range(len(R)) if (np.isfinite(own[i]) and LO < own[i] <= HI)
           or (rival and rival_mask(i).any())]
    locked = good = part = 0
    for i in inc:
        r = R[i]
        tr = r["state"] == "track" and r["u"] is not None
        riv = tr and on_rival(i, r)
        if tr and (riv or on_target(i, r)):
            part += 1
        if tr and (riv or (r["bearing_err_deg"] is not None and r["bearing_err_deg"] < 3)):
            locked += 1
        if riv and has[i]:
            m, t = tmask[i].astype(bool), rival_mask(i)
            extra, cover = (m & ~t).sum() / max(m.sum(), 1), (m & t).sum() / max(t.sum(), 1)
            good += int(extra <= 0.25 and cover >= 0.6)
        elif r["mask_extra"] is not None and r["mask_extra"] <= 0.25 and r["mask_cover"] >= 0.6:
            good += 1
    notobj = wrong = off = 0
    for i, r in enumerate(R):
        tr = r["state"] == "track" and r["u"] is not None
        if tr and on_rival(i, r):
            continue
        if tr and not on_target(i, r):
            off += 1
        if r["mask_extra"] is not None and r["mask_extra"] > 0.35:
            notobj += 1
        if tr and r["bearing_err_deg"] > 5:
            wrong += 1
    n = max(len(inc), 1)
    return dict(part=100 * part / n, off=off, lock=100 * locked / n, outl=100 * good / n, notobj=notobj, wrong=wrong, n=len(inc))


def main():
    tag = sys.argv[1]
    for k, ref in REF.items():
        rows = []
        for p in sorted((D / f"{tag}_{k}").glob("*.jsonl")):
            q = D / ref / p.name
            if q.exists() and p.with_suffix(".npz").exists() and q.with_suffix(".npz").exists():
                rows.append((p.stem, score(q), score(p)))
        if not rows:
            continue
        print(f"== {k} ({len(rows)})  baseline 039 | {tag}   part-lock / off-object | lock / outline / not-object / counted")
        fmt = lambda d: f"{d['part']:5.1f} {d['off']:4d} | {d['lock']:5.1f} {d['outl']:5.1f} {d['notobj']:4d} {d['n']:4d}"
        for name, a, b in rows:
            print(f"{name:30s} {fmt(a)} || {fmt(b)}", flush=True)
        agg = lambda i: {f: (np.mean if f in ("part", "lock", "outl") else np.sum)([r[i][f] for r in rows]) for f in rows[0][1]}
        mm = lambda d: f"{d['part']:5.1f} {int(d['off']):4d} | {d['lock']:5.1f} {d['outl']:5.1f} {int(d['notobj']):4d} {int(d['n']):4d}"
        print(f"{'MEAN/SUM':30s} {mm(agg(1))} || {mm(agg(2))}", flush=True)


if __name__ == "__main__":
    main()
