"""t58/minor58.py: MAJOR vs MINOR spill blobs (user priority 2026-12-24: thin floor bands of almost the mover's contact-edge colour are minor).
A spill blob (lk51.leak_blobs: detected px outside truth dilated 7x7, >= LEAKMIN px, half res 180x320) is MINOR when ALL hold:
  thin   : band width (2 x max distance-transform - 1, half px) <= WMAX = 6 px  (s270 6859-6865: 4-5 px; T57 'A-thin' <= 6 px)
  along  : >= NEARF = 0.6 of its px lie within NEARD = 6 px of the truth mask (it hugs the mover outline, not a separate patch)
  colour : CIE76 dE between the blob's mean Lab and the mean Lab of the truth (mover) px within NEARD px of the blob <= DEMAX
Otherwise MAJOR. A spill FRAME is minor when all its blobs are minor. Thresholds are fixed before scoring candidates (see res/minor_def.md)."""
import numpy as np, cv2
WMAX, NEARF, NEARD, DEMAX = 6.0, 0.6, 6, 12.0


def lab(img):
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def blob_feat(img_half, blob, tmh, L=None):
    L = lab(img_half) if L is None else L
    dt = cv2.distanceTransform(np.pad(blob, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    width = float(2 * dt.max() - 1)
    dtt = cv2.distanceTransform((~tmh).astype(np.uint8), cv2.DIST_L2, 5)
    near = float((dtt[blob] <= NEARD).mean()) if tmh.any() else 0.0
    side = tmh & (cv2.dilate(blob.astype(np.uint8), np.ones((2 * NEARD + 1,) * 2, np.uint8)) > 0)
    dE = float(np.linalg.norm(L[blob].mean(0) - L[side].mean(0))) if side.sum() >= 5 else 999.0
    minor = width <= WMAX and near >= NEARF and dE <= DEMAX
    return dict(area=int(blob.sum()), width=round(width, 1), near=round(near, 2), dE=round(dE, 1), minor=bool(minor))


def frame_kind(img_half, blobs, tmh):
    """blobs = lk51.leak_blobs list; returns ('minor'|'major'|None, [feat per blob])"""
    if not blobs: return None, []
    L = lab(img_half); fs = [blob_feat(img_half, b[3], tmh, L) for b in blobs]
    return ('minor' if all(f['minor'] for f in fs) else 'major'), fs
