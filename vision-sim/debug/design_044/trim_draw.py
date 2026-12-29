"""Draw the trim decision on frames: crop | edges (white) + net target pixels (yellow outline) | regions: taken
(green), still (red), others (grey) + truth outline (blue).  python debug/design_044/trim_draw.py NPZ f1,f2 OUT"""
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import boundary as B  # noqa: E402
import motion_net as MN  # noqa: E402

z = np.load(sys.argv[1]); frames = [int(a) for a in sys.argv[2].split(",")]
r = MN.Runner("Bb"); tg = int(z["target_geom"]); rows = []
for f in frames:
    o = r(z["noisy"][f], z["noisy"][f - 1], z["gyro_rel"][f], z["joint_step"][f], z["sensor_normal"][f - 1], z["sensor_height"][f - 1], z["K"])
    truth = z["target_alone"][f].astype(bool)
    n, lab = cv2.connectedComponents(o["mask"].astype(np.uint8), connectivity=8)
    dec = np.isin(lab, np.unique(lab[truth & (lab > 0)])) & (lab > 0)
    bx, by, bw, bh = cv2.boundingRect(dec.astype(np.uint8)); H, W = dec.shape
    pad = 2 * max(bw, bh) + 2
    x0, y0, x1, y1 = max(0, bx - pad), max(0, by - pad), min(W, bx + bw + pad), min(H, by + bh + pad)
    q = cv2.resize(o["q_lo"], (W, H))[y0:y1, x0:x1]; lt = cv2.resize(o["light_lo"], (W, H))[y0:y1, x0:x1]
    rgb = np.ascontiguousarray(z["noisy"][f][y0:y1, x0:x1]); d = dec[y0:y1, x0:x1]; t = truth[y0:y1, x0:x1]
    edge = B.colour_edges(rgb)
    m, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
    lo = np.log(np.clip(q, 1e-4, 1 - 1e-4) / np.clip(1 - q, 1e-4, 1))
    pr = np.pad(reg, 1, mode="edge")
    border = (reg > 0) & ((pr[:-2, 1:-1] != reg) | (pr[2:, 1:-1] != reg) | (pr[1:-1, :-2] != reg) | (pr[1:-1, 2:] != reg))
    cnt = np.bincount(reg[border], minlength=m).astype(float); mlo = np.bincount(reg[border], lo[border], m) / np.maximum(cnt, 1)
    touch = np.zeros(m, bool)
    for e in (reg[0, :], reg[-1, :], reg[:, 0], reg[:, -1]): touch[np.unique(e)] = True
    meet = np.zeros(m, bool); meet[np.unique(reg[d])] = True
    taken = (mlo > 0) & ~touch & (cnt > 0) & meet; taken[0] = False
    still = (mlo <= 0) & (cnt > 0) & ~taken; still[0] = False
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR); b = a.copy(); c = np.full_like(a, 90)
    b[edge] = 255
    cs, _ = cv2.findContours(d.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(b, cs, -1, (0, 255, 255), 1)
    c[np.isin(reg, np.nonzero(taken)[0])] = (0, 200, 0); c[np.isin(reg, np.nonzero(still)[0])] = (0, 0, 200); c[edge] = 255
    cs, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(c, cs, -1, (255, 120, 0), 1)
    row = np.hstack([a, np.full((a.shape[0], 3, 3), 255, np.uint8), b, np.full((a.shape[0], 3, 3), 255, np.uint8), c])
    s = 300 / row.shape[0]; row = cv2.resize(row, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    cv2.putText(row, f"f{f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    rows.append(row)
w = max(x.shape[1] for x in rows)
cv2.imwrite(sys.argv[3], np.vstack([np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0))) for x in rows])); print(sys.argv[3])
