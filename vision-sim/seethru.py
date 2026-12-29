"""See-through test (user 2026-11-20, design 050): is a blob a shadow cast on the floor around it?

A shadow is the same floor with less light: each pixel = k x the floor (k < 1), so in log intensity it is the floor
plus a constant - the floor's texture (log-gradients) shows through unchanged. A solid hides the floor: inside it the
texture is its own (plain: none). Per blob, on the tracker's blurred gray:
  S: the blob shrunk by 2 px (the 5x5 blur's radius: its own rim left out), R: a ring 3-8 px outside it, other blobs
  left out; samples every 3rd pixel (the blur's reach: neighbours nearly independent).
  per sample a = |grad log I|^2 - its noise (the blurred noise's difference variance / I^2, both directions).
  - R's texture not significant (plain floor) or too few samples: unknown (None) - no evidence either way.
  - shadow (True): S darker than R (one-sided, ALPHA), S's texture significant (not a plain solid, ALPHA), and S's mean
    texture not different from R's (two-sided, ALPHA).
  - else False.
"""
from __future__ import annotations

import cv2
import numpy as np

import motion_evidence as ME

PIXEL_NOISE = 3.0  # per channel (track_sim's camera); the gray: the weighted sum of 3 channels
_G = np.sqrt(0.299 ** 2 + 0.587 ** 2 + 0.114 ** 2) * PIXEL_NOISE
_k = cv2.getGaussianKernel(5, 0)[:, 0]
_K2 = np.outer(_k, _k)
# variance of a 1-px difference of the blurred noise: 2 s^2 (sum g^2 - sum g(x) g(x+1))
VAR_D = 2 * _G ** 2 * (float((_K2 ** 2).sum()) - float((_K2[:, :-1] * _K2[:, 1:]).sum()))
Z1 = ME.Z(ME.ALPHA)
Z2 = ME.Z(ME.ALPHA / 2)
STEP = 3
MIN_N = 20


def _samples(L, I, m):
    gx = L[:, 1:] - L[:, :-1]
    gy = L[1:, :] - L[:-1, :]
    ok = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1]
    e = gx[:-1, :] ** 2 + gy[:, :-1] ** 2
    n = 2 * VAR_D / np.maximum(I[:-1, :-1], 1.0) ** 2
    sel = np.zeros_like(ok)
    sel[::STEP, ::STEP] = True
    k = ok & sel
    return (e - n)[k], I[:-1, :-1][k]


def _mean_se(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def seethru(gray, blob, others=None):
    """gray: the tracker's blurred gray (uint8); blob: bool mask; others: bool mask of other blobs. -> True/False/None"""
    ys, xs = np.nonzero(blob)
    if len(xs) == 0:
        return None
    h, w = gray.shape
    x0, x1 = max(xs.min() - 10, 0), min(xs.max() + 11, w)
    y0, y1 = max(ys.min() - 10, 0), min(ys.max() + 11, h)
    b = blob[y0:y1, x0:x1].astype(np.uint8)
    I = gray[y0:y1, x0:x1].astype(np.float32)
    L = np.log(np.maximum(I, 1.0))
    S = cv2.erode(b, np.ones((5, 5), np.uint8)) > 0
    R = (cv2.dilate(b, np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(b, np.ones((7, 7), np.uint8)) > 0)
    if others is not None:
        R &= ~(cv2.dilate(others[y0:y1, x0:x1].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    aS, iS = _samples(L, I, S)
    aR, iR = _samples(L, I, R)
    if len(aS) < MIN_N or len(aR) < MIN_N:
        return None
    mR, sR = _mean_se(aR)
    if mR <= Z1 * sR:
        return None  # plain floor: a shadow and a plain solid look alike
    mS, sS = _mean_se(aS)
    dI, sI = float(iR.mean() - iS.mean()), float(np.sqrt(iR.var(ddof=1) / len(iR) + iS.var(ddof=1) / len(iS)))
    darker = dI > Z1 * sI
    textured = mS > Z1 * sS
    same = abs(mS - mR) <= Z2 * np.hypot(sS, sR)
    return bool(darker and textured and same)


def stats(gray, blob, others=None):
    """the numbers behind the decision (debug)"""
    ys, xs = np.nonzero(blob)
    h, w = gray.shape
    x0, x1 = max(xs.min() - 10, 0), min(xs.max() + 11, w)
    y0, y1 = max(ys.min() - 10, 0), min(ys.max() + 11, h)
    b = blob[y0:y1, x0:x1].astype(np.uint8)
    I = gray[y0:y1, x0:x1].astype(np.float32)
    L = np.log(np.maximum(I, 1.0))
    S = cv2.erode(b, np.ones((5, 5), np.uint8)) > 0
    R = (cv2.dilate(b, np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(b, np.ones((7, 7), np.uint8)) > 0)
    if others is not None:
        R &= ~(cv2.dilate(others[y0:y1, x0:x1].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    aS, iS = _samples(L, I, S)
    aR, iR = _samples(L, I, R)
    return dict(nS=len(aS), nR=len(aR), texS=_mean_se(aS) if len(aS) > 1 else None, texR=_mean_se(aR) if len(aR) > 1 else None,
                IS=float(iS.mean()) if len(iS) else None, IR=float(iR.mean()) if len(iR) else None)
