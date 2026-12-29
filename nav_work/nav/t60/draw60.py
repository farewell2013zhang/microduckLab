"""t60/draw60.py: drawing helpers shared by score60.py and video60.py (half-res masks 180 x 320 -> 360 x 640 panels).
Colours: magenta outline + hatch = detected, green = truth mover, cyan = spill blob, thin blue outline + light blue tint = neutral. Never red."""
import numpy as np, cv2
H, W = 320, 180
MAG = (255, 0, 255); GRN = (0, 255, 0); CYA = (255, 255, 0); NEU = (255, 150, 40)


def unpack(p): return np.unpackbits(p)[:H * W].reshape(H, W).astype(bool)
def half(m): return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
def dil(m, k): return cv2.dilate(m.astype(np.uint8), k) > 0


def hatch(shape, step=10):
    h, w = shape; yy, xx = np.mgrid[:h, :w]; return ((xx + yy) % step) < 2


def panel(img, regs, tmh, neu, blobs, lines):
    im = img.copy(); rt = img.copy(); hm = hatch((640, 360))
    up = lambda m: cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST)
    nu = up(neu) > 0; rt[nu] = (rt[nu] * 0.75 + np.array([255, 210, 150]) * 0.25).astype(np.uint8)
    cs, _ = cv2.findContours(nu.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, NEU, 1)
    for m in regs:
        u = up(m) > 0; rt[u & hm] = MAG; cs, _ = cv2.findContours(up(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, MAG, 3)
    cs, _ = cv2.findContours(up(tmh), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, GRN, 2)
    for b in blobs:
        cs, _ = cv2.findContours(up(b), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, CYA, 2)
    pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), rt])
    cv2.putText(pan, 'original', (8, 26), 0, 0.7, (255, 255, 255), 2)
    for i, s in enumerate(lines): cv2.putText(pan, s, (372, 26 + 22 * i), 0, 0.5, (255, 255, 255), 2)
    cv2.rectangle(pan, (364, 586), (724, 640), (0, 0, 0), -1)
    cv2.putText(pan, 'magenta outline+hatch = detected', (370, 601), 0, 0.42, (255, 255, 255), 1)
    cv2.putText(pan, 'green = truth mover  cyan = spill blob', (370, 618), 0, 0.42, (255, 255, 255), 1)
    cv2.putText(pan, 'blue outline/tint = neutral (plant/leaf)', (370, 635), 0, 0.42, (255, 255, 255), 1)
    return pan


