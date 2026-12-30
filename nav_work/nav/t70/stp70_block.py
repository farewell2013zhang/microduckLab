

# ---------------- T70 STP helpers (inserted by mk_hold70.py)
STPS = dict(static=0, cont=0, frames_cut=0)


def stp_frames(clip, g, mg, lm, L_, TRK, tr):
    """T70 STP: evidence frames before the arrival at lags L_, 1.5 L_, 2 L_, 3 L_ (<= 3 LMAX) where the object's own known mask (held /
    confirmed) does not overlap the current mask (< SOV); unknown position = the kinematic assumption (as before). First two."""
    out = []
    for q in (1.0, 1.5, 2.0, 3.0):
        L = int(round(q * L_)); h = lm - L
        if L > 3 * BG.BP['LMAX'] or h < 0: break
        mh = TRK.get(h, tr.get(h))
        if mh is not None:
            wm = cv2.warpPerspective(mh.astype(np.uint8), homog(clip, h, g, 1), (W, H), flags=cv2.INTER_NEAREST) > 0
            if (wm & mg).sum() >= HP['SOV'] * mg.sum(): STPS['frames_cut'] += 1; continue
        out.append((-1, h))
        if len(out) == 2: break
    return out


def slip_cc(Hd, tr, AP, g, mg, TMs):
    """T70 STP: region statistics of the current mask vs the stored object model (anchor + confirmed frames; in units of the model's own
    variability, as RQX). None = no model (then the hold is not ended)."""
    if 's' not in AP: return None
    if 'm' not in TMs: TMs['m'] = tex_model(Hd, tr, AP)
    TM = TMs['m']
    if TM is None: return None
    s = AP['s']; pal = TX.palette(Hd.clip); m = _up(mg, s)
    y0, y1, x0, x1 = bbox(m); y0, x0 = max(0, y0 - 2), max(0, x0 - 2); y1, x1 = y1 + 2, x1 + 2
    ci, gi, _ = TX.features(np.ascontiguousarray(_img(Hd, g, s)[y0:y1, x0:x1]), pal); F = TX.onehot(ci, gi, len(pal))
    u, n = TX.mask_desc(F, m[y0:y1, x0:x1], len(pal))
    return float(TX.dist(u, TM['u']) / max(TX.P['KM'] * TM['nu'], TX.floor_(min(n, TM['n'])), 0.05))

