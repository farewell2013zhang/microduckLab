"""t51/clip51.py: twin frames with renderer near-plane clipping of the mover (MuJoCo znear 0.142 m; found by main, t51/persp/persp51.py).
Invalid twin images (a real camera does not clip): excluded from scoring +-2 frames, as target frames and for false/leak blobs."""
EV = {'t42v_l_s217': [(3057, 3077), (4642, 4644), (7495, 7519), (7815, 7831), (7991, 7997), (9752, 9776), (9840, 9848)],
      't42v_l_s218': [(1685, 1708), (1970, 1991), (5319, 5345), (5351, 5379), (5679, 5758), (5772, 5772), (5782, 5782), (6280, 6301)],
      't42v_l_s233': []}
PAD = 2


def clipped(tag, f):
    return any(a - PAD <= f <= b + PAD for a, b in EV.get(tag, []))
