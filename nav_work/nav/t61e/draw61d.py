"""t61d/draw61d.py: original | result panel with the title ABOVE and the legend BELOW the images (extra canvas, nothing hides the bottom
rows), and a 3x zoom crop (original | result) of every small wrong region (< 400 full-res px = < 100 half-res px) below the legend.
Colours: magenta outline + hatch = detected (never red), green = truth mover, cyan = spill blob, yellow = own shadow / reflection region,
blue outline + tint = neutral (yard plants / leaves)."""
import numpy as np, cv2
MAG, GRN, CYA, YEL, NEU = (255, 0, 255), (0, 220, 0), (255, 255, 0), (0, 230, 255), (255, 160, 60)
PW, PH = 360, 640


def hatch(shape, step=10):
    h, w = shape; yy, xx = np.mgrid[:h, :w]; return ((xx + yy) % step) < 2


def up(m): return cv2.resize(m.astype(np.uint8), (PW, PH), interpolation=cv2.INTER_NEAREST)


def panel(img, regs, tmh, lines, blobs=(), neu=None, wrong=(), own=()):
    """img half (320x180) or full (640x360) BGR; regs / tmh / blobs / neu / wrong / own: half-res bool masks (blobs may be lk51 tuples)"""
    im = cv2.resize(img, (PW, PH), interpolation=cv2.INTER_LINEAR); rt = im.copy(); hm = hatch((PH, PW))
    if neu is not None and neu.any():
        nu = up(neu) > 0; rt[nu] = (rt[nu] * 0.75 + np.array([255, 210, 150]) * 0.25).astype(np.uint8)
        cs, _ = cv2.findContours(nu.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, NEU, 1)
    for m in regs:
        u = up(m) > 0; rt[u & hm] = MAG
        cs, _ = cv2.findContours(up(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, MAG, 3)
    cs, _ = cv2.findContours(up(tmh), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, GRN, 2)
    for b in blobs:
        b = b[3] if isinstance(b, tuple) else b
        cs, _ = cv2.findContours(up(b), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, CYA, 2)
    for b in own:
        cs, _ = cv2.findContours(up(b), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, YEL, 2)
    cv2.putText(im, 'original', (8, 22), 0, 0.6, (255, 255, 255), 2); cv2.putText(rt, 'result', (8, 22), 0, 0.6, (255, 255, 255), 2)
    body = np.hstack([im, np.full((PH, 4, 3), 255, np.uint8), rt]); Wt = body.shape[1]
    th = 12 + 22 * max(len(lines), 1); top = np.zeros((th, Wt, 3), np.uint8)
    for i, s in enumerate(lines): cv2.putText(top, s, (8, 22 + 22 * i), 0, 0.55, (255, 255, 255), 1 if i else 2)
    leg = np.zeros((48, Wt, 3), np.uint8)
    cv2.putText(leg, 'magenta outline+hatch = detected   green = truth mover', (8, 18), 0, 0.45, (255, 255, 255), 1)
    cv2.putText(leg, 'cyan = spill blob   yellow = own shadow/reflection   blue = neutral', (8, 38), 0, 0.45, (255, 255, 255), 1)
    rows = [top, body, leg]
    small = [w for w in wrong if 0 < w.sum() < 100][:4]
    if small:
        crops = []
        for w in small:
            ys, xs = np.nonzero(up(w)); cy, cx = int(ys.mean()), int(xs.mean()); S = 60
            y0 = int(np.clip(cy - S // 2, 0, PH - S)); x0 = int(np.clip(cx - S // 2, 0, PW - S))
            a = cv2.resize(im[y0:y0 + S, x0:x0 + S], (3 * S, 3 * S), interpolation=cv2.INTER_NEAREST)
            b = cv2.resize(rt[y0:y0 + S, x0:x0 + S], (3 * S, 3 * S), interpolation=cv2.INTER_NEAREST)
            crops.append(np.hstack([a, np.full((3 * S, 2, 3), 255, np.uint8), b, np.full((3 * S, 6, 3), 0, np.uint8)]))
            cv2.rectangle(body, (PW + 4 + x0, y0), (PW + 4 + x0 + S, y0 + S), CYA, 1)
        lab = np.zeros((22, Wt, 3), np.uint8); cv2.putText(lab, '3x zoom of small wrong regions (cyan box): original | result', (8, 16), 0, 0.45, (255, 255, 255), 1)
        rows.append(lab)
        for i in range(0, len(crops), 2):
            r = np.hstack(crops[i:i + 2]); pad = np.zeros((r.shape[0], Wt, 3), np.uint8); pad[:, :min(Wt, r.shape[1])] = r[:, :Wt]; rows.append(pad)
    return np.vstack(rows)
