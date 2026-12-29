"""figure_score.py VARIANT...: the walking figure runs (data/fig_<variant>/*.jsonl) scored on the WHOLE figure (the
recorder's mask_extra / mask_cover use the torso only): lock = the tracker's point on the figure (or within 3 deg of
the torso), outline = extra <= 0.25 and cover >= 0.6 against the figure's visible pixels, over frames showing it."""
import json, sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parents[3] / "data"
for v in sys.argv[1:]:
    for p in sorted((D / f"fig_{v}").glob("*.jsonl")):
        z = np.load(p.with_suffix(".npz")); R = [json.loads(l) for l in open(p)]
        g, tm, has, sid, st = z["figure_geoms"], z["tracker_mask"], z["has_tracker_mask"], z["seg_id"], z["seg_type"]
        good = n = lock = 0; ex, cv = [], []
        for i, r in enumerate(R):
            fig = (st[i] == 5) & np.isin(sid[i], g)
            if not fig.any():
                continue
            n += 1
            if r["state"] == "track" and r["u"] is not None:
                u, v_ = int(np.clip(r["u"], 0, fig.shape[1] - 1)), int(np.clip(r["v"], 0, fig.shape[0] - 1))
                if fig[max(0, v_ - 3):v_ + 4, max(0, u - 3):u + 4].any() or (r["bearing_err_deg"] or 99) < 3:
                    lock += 1
            if has[i]:
                m = tm[i].astype(bool); e = (m & ~fig).sum() / max(m.sum(), 1); c = (m & fig).sum() / max(fig.sum(), 1)
                ex.append(e); cv.append(c); good += int(e <= 0.25 and c >= 0.6)
        print(f"{v:8s} {p.stem:20s} frames {n:3d}  lock {100 * lock / max(n, 1):5.1f}  outline {100 * good / max(n, 1):5.1f}  median extra {np.median(ex):.2f} cover {np.median(cv):.2f}")
