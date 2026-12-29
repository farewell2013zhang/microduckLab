"""t43b/tune43b.py: post-hoc rel43b verdict from the stored evidence vectors (eval43b.py output), any verdict setting.
verdict_vec(V, p) -> codes (1 move, 2 still, 0 cannot tell) for all rows; same logic as rel43b.verdict_rel."""
import numpy as np


def verdict_vec(V, p):
    n = len(V); out = np.zeros(n, int)
    border, area, fd, nc = V[:, 0], V[:, 1], V[:, 2], V[:, 3]
    cw, ct, cn = V[:, 4], V[:, 5], V[:, 6]
    why = (np.nan_to_num(border) >= 1) | (np.nan_to_num(fd, nan=99) < p['NEAR']) | (np.nan_to_num(area) > p['AREA'])
    mv = (np.nan_to_num(cn) >= p['NMIN']) & (np.nan_to_num(cw) >= p['MF'] * np.maximum(np.nan_to_num(ct), 1e-6))
    st = np.stack([V[:, 7 + 6 * k] for k in range(5)], 1); Wm = np.stack([V[:, 8 + 6 * k] for k in range(5)], 1)
    Wt = np.stack([V[:, 9 + 6 * k] for k in range(5)], 1); ns = np.stack([V[:, 11 + 6 * k] for k in range(5)], 1)
    cs = np.stack([V[:, 12 + 6 * k] for k in range(5)], 1)
    tested = st == 2; lags = np.array(p['RLAGS'])
    ntest = tested.sum(1); longok = (tested & (lags[None] >= p['SLAG'])).any(1)
    mixed = (tested & (np.nan_to_num(Wm) >= 0.5 * p['MF'] * np.maximum(np.nan_to_num(Wt), 1e-6))).any(1)
    Wm0 = np.where(tested, np.nan_to_num(Wm), -1); bk = Wm0.argmax(1)   # mirrors max(tested, key=Wm) (first max)
    bns = ns[np.arange(n), bk]; bcs = cs[np.arange(n), bk]
    still = (ntest >= 2) & ~why & longok & ~mixed & (bns >= p['NS']) & (bcs >= p['CMIN'])
    if p.get('ANYMF'):
        aw, an = np.nan_to_num(V[:, 37]), np.nan_to_num(V[:, 38])
        mv = mv | ((an >= p['NMIN']) & (aw >= p['ANYMF'] * np.maximum(np.nan_to_num(ct), 1e-6)))
    out[still] = 2; out[mv] = 1
    return out
