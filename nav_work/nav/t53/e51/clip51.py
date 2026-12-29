"""t53/e51/clip51.py (replaces t51/clip51.py in the t53 evaluation): frames now come from t53/runs (near plane 1 cm, re-rendered
clipped parts, t53/compose53.py), so near-plane clipping is no longer excluded. Still excluded (+-PAD): frames where the CAMERA is
inside or within 1 cm of the mover box (the mover has no collision and passes through the duck; no camera can see that;
t53/inside53.py)."""
EV = {'t42v_l_s217': [(3213, 3213), (7817, 7831)],
      't42v_l_s218': [(5681, 5736), (5739, 5744), (5746, 5753), (5762, 5782)],
      't42v_l_s233': []}
PAD = 2


def clipped(tag, f):
    return any(a - PAD <= f <= b + PAD for a, b in EV.get(tag, []))
