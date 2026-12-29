"""2-D convex polygon helpers for scoring vnav runs."""
import numpy as np


def sd(A, B):
    """Signed distance between convex polygons (N x 2, M x 2): > 0 gap, < 0 penetration depth."""
    best = np.inf
    for P in (A, B):
        for k in range(len(P)):
            e = P[(k + 1) % len(P)] - P[k]
            n = np.array([e[1], -e[0]]) / np.hypot(*e)
            a, b = A @ n, B @ n
            ov = min(a.max() - b.min(), b.max() - a.min())
            if ov < 0:
                break
            best = min(best, ov)
        else:
            continue
        # separated: closest vertex-edge distance either way
        def ps(p, q0, q1):
            d = q1 - q0; t = np.clip(((p - q0) @ d) / (d @ d), 0, 1); return np.hypot(*(p - q0 - t * d))
        return min(ps(p, Q[k], Q[(k + 1) % len(Q)]) for P_, Q in ((A, B), (B, A)) for p in P_ for k in range(len(Q)))
    return -best
