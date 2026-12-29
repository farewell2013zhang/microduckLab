"""t38/truth38.py: T38 truth fix for close-range frames (user 2026-12-16: messy green truth on table/rug at f1323 of t9f2_l_s37).
Cause: when the box is near (clip = straddles the near plane, or dist < NEAR) the projected outline covers most of the image, so
truth_v19 (box colour band AND outline) also takes red/brown scene pixels (rug, table, red cube) far from the box.
Fix (one-object rule: the target is one connected region): connected components of the truth_v19 mask;
 - clip frames: the box reaches behind the camera, so any unoccluded visible part runs to the image border -> keep only
   components touching the border (within 2 px);
 - other near frames (dist < NEAR): keep the largest component and components >= KF of it or touching it (dilated 5 px).
Frames with dist >= NEAR and no clip are unchanged. truth_v38(bgr, Z, i) -> (mask, cannot-tell)."""
import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth')
from truth19 import truth_v19, NEAR
KF = 0.1


def filt(m, clip, near):
    if not (clip or near) or not m.any(): return m
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    H, W = m.shape; keep = np.zeros(n, bool)
    if clip:
        x, y, w, h = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
        keep = (x <= 2) | (y <= 2) | (x + w >= W - 2) | (y + h >= H - 2)
    else:
        a = st[:, 4].copy(); a[0] = 0; L = int(a.argmax())
        dl = cv2.dilate((lab == L).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        touch = np.zeros(n, bool); touch[np.unique(lab[dl & m])] = True
        keep = (a >= KF * a[L]) | touch
    keep[0] = False
    return keep[lab]


def truth_v38(bgr, Z, i):
    m, unk = truth_v19(bgr, Z, i)
    return filt(m, bool(Z['clip'][i]), float(Z['dist'][i]) < NEAR), unk
