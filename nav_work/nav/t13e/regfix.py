"""t13e/regfix.py (diagnostic only): correct the given camera step of a scene by the picture: residual shift of the carried frame
before (phase correlation) -> small extra rotation about x/y, iterated twice. fix_scene(S) -> S with corrected rel."""
import numpy as np, cv2, motion_net as MN

def _resid(S, f, R):
    now = S['fr'][f]; prev = S['fr'][f - 1]
    pc, valid = MN.carried(prev, R, S['step'][f], S['normal'][f - 1], float(S['height'][f - 1]), S['K'])
    a = cv2.cvtColor(now, cv2.COLOR_RGB2GRAY).astype(np.float32); b = cv2.cvtColor(pc.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    v = valid > 0.5; b = np.where(v, b, a)
    (dx, dy), resp = cv2.phaseCorrelate(b, a, cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F))
    return dx, dy, resp

def fix_scene(S):
    rel = np.array(S['rel']).copy(); fx, fy = S['K'][0, 0], S['K'][1, 1]
    for f in range(1, len(rel)):
        R = rel[f]
        for _ in range(2):
            dx, dy, resp = _resid(S, f, R)
            if resp < 0.1 or np.hypot(dx, dy) > 12: break
            # now = K Rc K^-1 carried: a shift (dx, dy) in now ~ rotation about y by dx/fx, about x by -dy/fy (camera coords)
            Rc = cv2.Rodrigues(np.array([-dy / fy, dx / fx, 0.0]))[0]
            R = Rc @ R
        rel[f] = R
    return dict(S, rel=rel)
