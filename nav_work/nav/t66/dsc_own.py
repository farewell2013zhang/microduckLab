"""t61d/dsc_own.py: own detached shadow / reflection test (copy of dsc61d.comps/below/isown, used by score61d)"""
import numpy as np, cv2
def comps(t):
    """one bbox dict per truth mover (connected component >= 10 half px)"""
    n, lab, st, cen = cv2.connectedComponentsWithStats(t.astype(np.uint8), 8); out = []
    for i in range(1, n):
        if st[i, 4] < 10: continue
        x, y, w, h = st[i, :4]; out.append(dict(x0=x, x1=x + w - 1, y0=y, y1=y + h - 1, cx=cen[i, 0], cy=cen[i, 1], w=w, h=h))
    return out
def below(m, b):
    ys, xs = np.nonzero(m)
    if not len(xs) or b is None: return None
    bx, by = xs.mean(), ys.mean()
    if by > b['y1'] and ys.min() > b['cy'] and by - b['y1'] <= max(6 * b['h'], 40) and abs(bx - b['cx']) <= 3 * max(b['w'], 4): return bx, by
    return None
def isown(m, f, FR, TH):
    for b in comps(TH(f)):
        p = below(m, b)
        if p is None: continue
        pairs = []
        for g in range(f - 3, f + 4):
            if g == f or g not in FR: continue
            cg = comps(TH(g))
            if not cg: continue
            bg = min(cg, key=lambda c: np.hypot(c['cx'] - b['cx'], c['cy'] - b['cy']))
            if np.hypot(bg['cx'] - b['cx'], bg['cy'] - b['cy']) > 3 * max(b['w'], b['h']) + 10: continue
            best = None
            for mg in FR[g]:
                q = below(mg, bg)
                if q is None: continue
                d = np.hypot(q[0] - p[0], q[1] - p[1])
                if d <= 2 * bg['w'] + abs(bg['cx'] - b['cx']) + 6 and (best is None or d < best[0]): best = (d, q)
            if best: pairs.append((best[1][0] - p[0], bg['cx'] - b['cx'], bg['cy'] - b['cy']))
        if len(pairs) < 2 or max(np.hypot(dx, dy) for _, dx, dy in pairs) < 2: continue
        if all(abs(xb - xt) <= max(3, 0.5 * abs(xt)) for xb, xt, _ in pairs): return True
    return False
