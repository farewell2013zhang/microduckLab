"""Step 3 data: every region the layered model gives, on recorded runs, with its light cues and its truth label
(truth from the recorder's extra renders: without shadows, without floor reflections, the target alone; used here
only to label, never by the tracker).

  python debug/design_038/collect_light_cues.py data/seq037F3 out.jsonl [world ...]
"""

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tracker import FLAGS, hue_likeness  # noqa: E402

FLAGS.update({"pieces2", "layers", "precise"})
import edge_regions as ER  # noqa: E402
import motion_evidence as ME  # noqa: E402
from scene_tracker import SurfaceNet  # noqa: E402


def fine(img):
    return cv2.subtract(img.astype(np.float32), cv2.GaussianBlur(img, (15, 15), 0).astype(np.float32))


def see_through(now_g, then_g, mask):
    """now = a * then + rest over the mask (camera taken out): a and its z (independent samples by CORR_LEN)."""
    n = int(mask.sum())
    if n < 9:
        return None, None
    a_now, a_then = fine(now_g)[mask], fine(then_g)[mask]
    ss = float((a_then * a_then).sum())
    if ss <= 1e-6:
        return None, None
    a = float((a_now * a_then).sum() / ss)
    rest = a_now - a * a_then
    n_eff = max(1.0, n / ME.CORR_LEN**2)
    sd = float(np.sqrt(max(rest.var(), 1e-9) / ss * n / n_eff))
    return a, a / sd


def main():
    folder, out_path = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    net = SurfaceNet()
    out = open(out_path, "w")
    for path in sorted(glob.glob(f"{folder}/*.npz")):
        world = Path(path).stem
        if only and world not in only:
            continue
        z = np.load(path)
        K = z["K"]
        n_frames = len(z["noisy"])
        floor_id = None
        for f in range(1, min(n_frames, int(__import__("os").environ.get("MAXF", n_frames)))):
            R, t = z["flow_R"][f], z["flow_t"][f]
            nrm, h = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
            H = K @ (R + np.outer(t, nrm) / h) @ np.linalg.inv(K)
            now, then = z["noisy"][f], z["noisy"][f - 1]
            objects = net.objects(now)
            light = net.last_light
            regs = ER.moving_regions(ER.closed_regions(then), ER.closed_regions(now), H, now, objects, then, camera=(K, (R, t, z["flow_cov"][f], (nrm, h))))
            if not regs:
                continue
            clean = z["clean"][f].astype(np.int16)
            shadow = np.abs(clean - z["no_shadow"][f]).sum(-1) > 30
            refl = np.abs(clean - z["no_reflection"][f]).sum(-1) > 30
            target = z["target_alone"][f].astype(bool)
            seg = z["seg_id"][f]
            if floor_id is None:
                ids, cnt = np.unique(seg[-40:], return_counts=True)
                floor_id = int(ids[np.argmax(cnt)])
            thing = (seg != floor_id) & (seg >= 0) & ~shadow & ~refl
            up = (-nrm)[:2]
            up = up / max(np.linalg.norm(up), 1e-9)
            perp = np.array([-up[1], up[0]])
            g_now = cv2.GaussianBlur(cv2.cvtColor(now, cv2.COLOR_RGB2GRAY), (5, 5), 0)
            g_then = cv2.warpPerspective(cv2.GaussianBlur(cv2.cvtColor(then, cv2.COLOR_RGB2GRAY), (5, 5), 0), H, (now.shape[1], now.shape[0]))
            lab_img = cv2.cvtColor(now, cv2.COLOR_RGB2LAB).astype(np.float32)
            masks = []
            for r in regs:
                x, y, w, hh = r["new"].box
                m = np.zeros(target.shape, bool)
                m[y : y + hh, x : x + w] = r["new"].mask
                masks.append(m)
            for i, (r, m) in enumerate(zip(regs, masks)):
                area = int(m.sum())
                fr = {k: float((v & m).sum()) / area for k, v in (("target", target), ("shadow", shadow & ~target), ("refl", refl & ~target), ("thing", thing & ~target))}
                label = max(fr, key=fr.get) if max(fr.values()) > 0.5 else "floor"
                if label in ("shadow", "refl"):
                    label = "light"
                # where it was a frame ago, by its shift: the strip it has just moved onto
                d = np.asarray(r["flow"], float)
                M = np.float32([[1, 0, -d[0]], [0, 1, -d[1]]])
                was = cv2.warpAffine(m.astype(np.uint8), M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0
                fresh = m & ~cv2.dilate(was.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                a_all, z_all = see_through(g_now, g_then, cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                a_fr, z_fr = see_through(g_now, g_then, fresh)
                ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                here, around = lab_img[m].mean(0), lab_img[ring].mean(0) if ring.any() else lab_img[m].mean(0)
                ys, xs = np.nonzero(m)
                c = np.array([xs.mean(), ys.mean()])
                # stacking: another region above it (along up), overlapping it across gravity, moving with it across gravity
                best = None
                for j, (r2, m2) in enumerate(zip(regs, masks)):
                    if j == i:
                        continue
                    ys2, xs2 = np.nonzero(m2)
                    c2 = np.array([xs2.mean(), ys2.mean()])
                    height = float((c2 - c) @ up)
                    across_a = (np.c_[xs, ys] @ perp)
                    across_b = (np.c_[xs2, ys2] @ perp)
                    overlap = min(across_a.max(), across_b.max()) - max(across_a.min(), across_b.min())
                    span = min(np.ptp(across_a), np.ptp(across_b)) + 1
                    dperp = float(abs((np.asarray(r2["flow"]) - d) @ perp))
                    dup = float(abs((np.asarray(r2["flow"]) - d) @ up))
                    cand = dict(height=height, overlap=float(overlap / span), dperp=dperp, dup=dup, z2=float(r2.get("z", 0)), obj2=float(r2["object"]))
                    if height > 0 and overlap > 0 and (best is None or dperp < best["dperp"]):
                        best = cand
                row = dict(world=world, f=f, i=i, label=label, fr=fr, area=area, z=float(r.get("z", 0)), rank=float(r["rank"]), flow=d.tolist(),
                           net_obj=float(objects[m].mean()), net_light=float(light[m].mean()), a_all=a_all, z_all=z_all, a_fresh=a_fr, z_fresh=z_fr,
                           n_fresh=int(fresh.sum()), dL=float(here[0] - around[0]), hue=float(hue_likeness(here[1:], around[1:])), dab=float(np.linalg.norm(here[1:] - around[1:])),
                           above=best)
                out.write(json.dumps(row) + "\n")
            out.flush()
        print(world, "done", file=sys.stderr)


if __name__ == "__main__":
    main()
