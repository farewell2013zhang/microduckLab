"""shape_miss_plot.py: the 5 s8/s9 misses after the shape route - per miss: the nearest stored spin (grey), the query ToF
at the true pose (green) and at the best shape candidate for that spin (red); 6 m square, stored spin axes."""
import sys, os, math, numpy as np, cv2
__file__ = os.path.realpath(__file__); sys.argv = ['shape.py']
exec(open(os.path.join(os.path.dirname(__file__), 'shape.py')).read().split('\nrows = []')[0])
CASES = [(8, 24, 25), (8, 25, 24), (8, 29, 26), (9, 1, 0), (9, 4, 3)]
T = np.load('tofver_ovl0.5.npz')['P']; tiles = []; CLs = {}
def tr(P, th, d):
    c, s_ = math.cos(th), math.sin(th); return P @ np.array([[c, -s_], [s_, c]]).T + d
for sd, q, s in CASES:
    if sd not in CLs:
        CLs[sd] = clouds(sd)
    Q, S = CLs[sd][q], CLs[sd][s]; SH = np.load(f'shape_s{sd}.npz')['P']
    r = SH[(SH[:, 1] == q) & (SH[:, 2] == s)]; b = r[np.argmax(r[:, 5])]
    tth = Q['off'] - S['off']; c, s_ = math.cos(-S['off']), math.sin(-S['off']); dt = np.array([[c, -s_], [s_, c]]) @ (Q['pos'] - S['pos'])
    ft = float(fscore(Q, S, np.array([tth]), np.array([dt[0]]), np.array([dt[1]]))[0])
    t = T[(T[:, 0] == sd) & (T[:, 1] == q) & (T[:, 2] == s)]
    img = np.full((620, 600, 3), 255, np.uint8); px = lambda P: (np.clip(P * 100 + 300, 0, 599)).astype(int)
    for P, col in ((S['P'], (160, 160, 160)), (tr(Q['P'], tth, dt), (0, 170, 0)), (tr(Q['P'], b[8], b[9:11]), (0, 0, 230))):
        for x, y in px(P):
            img[620 - 20 - y if 600 - y < 600 else 0, x] = col
    cv2.drawMarker(img, (300, 300 + 20), (230, 0, 0), cv2.MARKER_CROSS, 14, 2)
    p = px(dt[None])[0]; cv2.drawMarker(img, (int(p[0]), 620 - 20 - int(p[1])), (0, 170, 0), cv2.MARKER_CROSS, 14, 2)
    p = px(b[None, 9:11])[0]; cv2.drawMarker(img, (int(p[0]), 620 - 20 - int(p[1])), (0, 0, 230), cv2.MARKER_CROSS, 14, 2)
    cr = 'no camera candidate' if not len(t) else f'camera route: cam {int(t[0,4])}/{int(t[0,5])}, f {t[0,6]:.2f}'
    cv2.putText(img, f's{sd} q{q}->s{s} true dist {b[3]:.2f} m; ToF f at truth {ft:.2f}', (5, 14), 0, 0.42, (0, 0, 0), 1)
    cv2.putText(img, f'shape best f {b[5]:.2f} cam {int(b[4])} (off {b[6]:+.0f} deg {b[7]:.2f} m) red; {cr}', (5, 30), 0, 0.42, (0, 0, 0), 1)
    tiles.append(img)
top = np.hstack(tiles[:3]); bot = np.hstack(tiles[3:] + [np.full_like(tiles[0], 255)])
cv2.imwrite('shape_misses.png', np.vstack([top, bot])); print('ok')
