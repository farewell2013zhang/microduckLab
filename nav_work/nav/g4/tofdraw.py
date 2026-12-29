"""tofdraw.py SEED Q S: the stored spin's ToF points (grey), the query's at the ToF-found pose (red) and at the true
pose (green), 2 m square around the stored spin's centre (blue cross). Out tof_sSEED_Q_S.png."""
import sys, os, math, numpy as np, cv2
seed, q, s = map(int, sys.argv[1:4]); sys.argv = ['tofver.py']
src = open('tofver.py').read().split('\nrows = []\n')[0]; exec(src)
CL = clouds(seed); r = [x for x in C if x[0] == seed and x[1] == q and x[2] == s][0]
Q, S = CL[q], CL[s]
f, th, d = search(Q, S, r[10], np.array([r[11], r[12]]))
tth = Q['off'] - S['off']; c, s_ = math.cos(-S['off']), math.sin(-S['off']); dt = np.array([[c, -s_], [s_, c]]) @ (Q['pos'] - S['pos'])
PX = 150; W = int(6 * PX); im = np.full((W, W, 3), 255, np.uint8)
P_ = lambda p: (int(W / 2 + p[0] * PX), int(W / 2 - p[1] * PX))
for p in S['P'][::2]: cv2.circle(im, P_(p), 1, (150, 150, 150), -1)
for t, dd, col in ((tth, dt, (0, 170, 0)), (th, d, (0, 0, 230))):
    cc, ss = math.cos(t), math.sin(t)
    for p in Q['P'][::2]: cv2.circle(im, P_((cc * p[0] - ss * p[1] + dd[0], ss * p[0] + cc * p[1] + dd[1])), 1, col, -1)
    cv2.drawMarker(im, P_(dd), col, cv2.MARKER_CROSS, 14, 2)
cv2.drawMarker(im, P_((0, 0)), (255, 0, 0), cv2.MARKER_CROSS, 14, 2)
cv2.putText(im, f's{seed} q{q}->s{s} true dist {np.hypot(*dt):.2f} m, cam {int(r[4])}/{int(r[8])}; ToF f {f:.2f} red (found: {math.degrees(wrap(th-tth)):+.1f} deg, {np.hypot(*(d-dt)):.2f} m off), green = truth', (8, 18), 0, 0.45, (0, 0, 0), 1)
cv2.putText(im, 'grey: stored spin ToF hits (centre blue); 6 m square, odometry axes of the stored spin', (8, 38), 0, 0.45, (0, 0, 0), 1)
cv2.imwrite(f'tof_s{seed}_{q}_{s}.png', im); print(f'tof_s{seed}_{q}_{s}.png', f)
