"""t53d/clip51.py: copy of t53/e51/clip51.py + t54 tags (shadows it in the t53d scorer)."""
"""t53/e51/clip51.py (replaces t51/clip51.py in the t53 evaluation): frames now come from t53/runs (near plane 1 cm, re-rendered
clipped parts, t53/compose53.py), so near-plane clipping is no longer excluded. Still excluded (+-PAD): frames where the CAMERA is
inside or within 1 cm of the mover box (the mover has no collision and passes through the duck; no camera can see that;
t53/inside53.py)."""
EV = {'t42v_l_s217': [(3213, 3213), (7817, 7831)],
      't42v_l_s218': [(5681, 5736), (5739, 5744), (5746, 5753), (5762, 5782)],
      't42v_l_s233': [],
      # t54 (inside53.py 2026-12-22): camera inside / within 1 cm of the mover box
      't54a_l_s270': [(262, 264), (266, 275), (280, 282), (793, 795), (896, 920), (2794, 2795), (3157, 3168), (3170, 3180), (5588, 5590), (5594, 5599), (5619, 5621), (5660, 5693), (7792, 7796)],
      't54b_l_s271': [], 't54c_l_s272': [], 't54d_l_s275': [], 't54e_l_s276': []}
PAD = 2


def clipped(tag, f):
    return any(a - PAD <= f <= b + PAD for a, b in EV.get(tag, []))
