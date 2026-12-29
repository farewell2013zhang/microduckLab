"""edge_vel5 on recorded scenes, frame by frame: each piece mostly target (truth only picks and labels them)
judged as the main program does (shared-edge passes over the target pieces and their neighbours). The truth's
image motion of the target: its centroid now against its centroid a frame ago carried by the floor homography
(an approximation: a looming or turning target has no single shift). Under STILL_PX the truth is 'still'.
Every wrong frame drawn (original | result).
  python debug/design_039/edge_eval5.py file.npz [every] [out_dir]"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import edge_vel5 as V5  # noqa: E402

path = sys.argv[1]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 5
out_dir = sys.argv[3] if len(sys.argv) > 3 else None
z = np.load(path)
K = z["K"]
name = os.path.basename(path)[:-4]
MIN_AREA = 300
rows = []
for f in range(5, len(z["noisy"]), every):
    tg, tg0 = z["target_alone"][f].astype(bool), z["target_alone"][f - 1].astype(bool)
    if tg.sum() < 50 or tg0.sum() < 50:
        continue
    R, t = z["flow_R"][f], z["flow_t"][f]
    n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
    H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
    ys, xs = np.nonzero(tg0)
    p0 = H @ np.array([xs.mean(), ys.mean(), 1.0])
    ys, xs = np.nonzero(tg)
    v_true = np.array([xs.mean(), ys.mean()]) - p0[:2] / p0[2]
    cache = {}
    sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
    lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
    if os.environ.get("FLAT", "1") == "1":
        lab = ER.merge_flat(lab, sn, cache["unit"])
    cam = (K, (R, t, z["flow_cov"][f], (n, hh)))
    fl = z["floor_prob"][f].astype(np.float32) if z["floor_prob"].ndim == 3 else None  # the floor network's map (online)
    sel = [int(q) for q in np.unique(lab) if q > 0 and (lab == q).sum() >= MIN_AREA and tg[lab == q].mean() >= 0.5]
    if not sel:
        rows.append((f, None, v_true, None, ""))
        continue
    nb = set()
    for q in sel:
        ring = (cv2.dilate((lab == q).astype(np.uint8), np.ones((2 * (V5.R_OUT + 2) + 1,) * 2, np.uint8)) > 0) & (lab != q)
        nb |= {int(x) for x in np.unique(lab[ring]) if x > 0 and (lab == x).sum() >= MIN_AREA}

    def still_for(m):
        yy, xx = np.nonzero(m)
        s = ER.still_set(cam, H, float(xx.mean()), float(yy.mean()), steps=24)
        return V5.densify(*s) if s is not None else V5.densify(np.zeros((1, 2)))

    allq = sorted(set(sel) | nb)
    sts = {q: still_for(lab == q) for q in allq}
    moving = set()
    for it in range(4):
        new = {q for q in allq if V5.analyse_piece(lab == q, sn, st, valid, cache["unit"], sts[q], verbose=False, lab=lab, moving_nb=moving - {q}, floor=fl)[0] is not None}
        if new == moving:
            break
        moving = new
    draw = cv2.cvtColor(z["noisy"][f], cv2.COLOR_RGB2BGR).copy()
    for q in sel:
        m = lab == q
        v, _ = V5.analyse_piece(m, sn, st, valid, cache["unit"], sts[q], draw, verbose=False, lab=lab, moving_nb=moving - {q}, floor=fl)
        rows.append((f, q, v_true, v, V5.analyse_piece.verdict))
        truth_moves = np.hypot(*v_true) > V5.STILL_PX
        wrong = (v is None) == truth_moves
        if v is not None:
            yy, xx = np.nonzero(m)
            c = np.array([xx.mean(), yy.mean()])
            cv2.arrowedLine(draw, tuple(np.round(c).astype(int)), tuple(np.round(c + 3 * v).astype(int)), (255, 255, 0), 1, tipLength=0.2)
        if wrong and out_dir:
            os.makedirs(out_dir, exist_ok=True)
            org = cv2.cvtColor(z["noisy"][f], cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"{out_dir}/{name}_f{f}_p{q}.png", cv2.resize(np.concatenate([org, np.full((org.shape[0], 4, 3), 255, np.uint8), draw], 1), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print(f"f{f:3d} truth {np.round(v_true, 2)} " + " ".join(f"p{r[1]}:{('STAYS' if r[4] == 'stays' else 'CANNOT-TELL') if r[3] is None else np.round(r[3], 2)}" for r in rows if r[0] == f and r[1] is not None) + (" no target piece >= 300 px" if rows[-1][1] is None else ""), flush=True)
mv = [r for r in rows if r[1] is not None and np.hypot(*r[2]) > V5.STILL_PX]
st_ = [r for r in rows if r[1] is not None and np.hypot(*r[2]) <= V5.STILL_PX]
hit = [r for r in mv if r[3] is not None]
err = [np.hypot(*(r[3] - r[2])) for r in hit]
print(f"{name}: target pieces moving (truth > {V5.STILL_PX} px): {len(mv)}, judged moving {len(hit)} ({len(hit) / max(len(mv), 1):.3f}); "
      f"truth still: {len(st_)}, judged moving {sum(r[3] is not None for r in st_)}; frames without a target piece >= {MIN_AREA} px: {sum(r[1] is None for r in rows)}; "
      f"velocity error median/90 % {np.round(np.percentile(err, [50, 90]), 2) if err else '-'} px (truth: centroid shift)")
cnt = lambda rs, k: sum(r[3] is None and r[4] == k for r in rs)  # noqa: E731
print(f"  truth-moving pieces: moves {len(hit)}, says stays {cnt(mv, 'stays')}, cannot tell {cnt(mv, 'cannot tell')}")
fr = sorted({r[0] for r in mv})
det = [f_ for f_ in fr if any(r[0] == f_ and r[3] is not None for r in mv)]
print(f"  object level (frames whose target moves, some target piece judged moving): {len(det)}/{len(fr)} = {len(det) / max(len(fr), 1):.3f}")
