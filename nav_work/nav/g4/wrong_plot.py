"""wrong_plot.py OUT.png SEED:Q:S ...: draw tofver accepts - stored spin S ToF grey, query Q at the found transform red
(camera hypothesis -> tofver search), query at the TRUE relative pose green (where it really is relative to S);
plus the camera hypothesis votes, f both directions, f at truth. Stored spin axes, 8 m square."""
import sys, os, math, numpy as np, cv2
MYA = sys.argv[1:]; __file__ = os.path.realpath(__file__); sys.argv = ['tofver.py']
exec(open(os.path.join(os.path.dirname(__file__), 'tofver.py')).read().split('\nrows = []')[0])
tiles = []; CLs = {}
tr = lambda P, th, d: P @ np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]).T + d
for spec in MYA[1:]:
    sd, q, s = map(int, spec.split(':'))
    if sd not in CLs:
        CLs[sd] = clouds(sd)
    Q, S = CLs[sd][q], CLs[sd][s]
    r = C[(C[:, 0] == sd) & (C[:, 1] == q) & (C[:, 2] == s)][0]
    f, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
    c_, s2 = math.cos(-th), math.sin(-th); di = -np.array([[c_, -s2], [s2, c_]]) @ d
    fb = float(fscore(S, Q, np.array([-th]), np.array([di[0]]), np.array([di[1]]))[0])
    tth = Q['off'] - S['off']; c, s_ = math.cos(-S['off']), math.sin(-S['off']); dt = np.array([[c, -s_], [s_, c]]) @ (Q['pos'] - S['pos'])
    img = np.full((820, 800, 3), 255, np.uint8); px = lambda P: np.clip(P * 100 + 400, 0, 799).astype(int)
    for P, col in ((S['P'], (150, 150, 150)), (tr(Q['P'], tth, dt), (0, 170, 0)), (tr(Q['P'], th, d), (0, 0, 230))):
        for x, y in px(P):
            img[819 - y, x] = col
    for p, col in ((np.zeros(2), (230, 0, 0)), (dt, (0, 170, 0)), (d, (0, 0, 230))):
        a = px(p[None])[0]; cv2.drawMarker(img, (int(a[0]), 819 - int(a[1])), col, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, f's{sd} q{q}->s{s}: true distance {r[3]:.2f} m; camera {int(r[4])}/{int(r[8])}; ToF f {f:.2f} / back {fb:.2f}', (5, 15), 0, 0.45, (0, 0, 0), 1)
    cv2.putText(img, f'grey stored spin, red query at the accepted pose, green query at its true pose; 8 m square', (5, 33), 0, 0.42, (0, 0, 0), 1)
    tiles.append(img)
cv2.imwrite(MYA[0], np.hstack(tiles)); print('ok', MYA[0])
