"""t52/clip52.py: twin frames where the renderer near plane (0.142 m) cuts a VISIBLE part of the mover box (rescan by main 2026-12-20,
t51/persp/clipscan.py: box surface sampled, clipped point inside the image). Replaces t51/clip51.py (which missed e.g. s218 6275-6279,
1996-2001). Excluded from scoring +-2 frames."""
EV = {'t42v_l_s217': [(3056, 3077), (4641, 4645), (7494, 7519), (7815, 7831), (7991, 7997), (9752, 9776), (9839, 9848)],
      't42v_l_s218': [(1685, 1689), (1692, 1708), (1970, 1991), (1996, 2001), (5319, 5337), (5344, 5344), (5346, 5346), (5351, 5380),
                      (5679, 5760), (5763, 5764), (5768, 5768), (5771, 5771), (5773, 5773), (5778, 5782), (6275, 6302)],
      't42v_l_s233': [(9819, 9819)]}
PAD = 2


def clipped(tag, f):
    return any(a - PAD <= f <= b + PAD for a, b in EV.get(tag, []))
