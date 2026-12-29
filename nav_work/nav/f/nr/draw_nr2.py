"""draw_nr2.py LAB H2W RUN GOAL OUT: world frame - truth occupancy grey, own route regions (start orange, goal blue,
other passable green), own obstacles black, own track blue line, goal red."""
import sys, json, numpy as np, cv2
lab_p, h2wf, run, gi, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, tres, tx0, ty0 = T['occ'], float(T['res']), float(T['x0']), float(T['y0'])
hx, hy, hd = [float(v) for v in open(h2wf).read().split(',')]; c, s = np.cos(np.radians(hd)), np.sin(np.radians(hd))
b = open(lab_p, 'rb').read(); nl = b.index(b'\n'); h = json.loads(b[:nl])
lab = np.frombuffer(b[nl + 1:], np.uint8).reshape(h['h'], h['w']); cells = np.frombuffer(open(lab_p + '.cells', 'rb').read(), np.uint8).reshape(h['h'], h['w'])
P = 100; im = np.full((int(occ.shape[0] * tres * P), int(occ.shape[1] * tres * P), 3), 255, np.uint8)
w2p = lambda x, y: (int((x - tx0) * P), int(im.shape[0] - (y - ty0) * P))
sm = cv2.resize(occ.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)[::-1]
im[sm > 0] = (190, 190, 190)
col = {1: (140, 210, 140), 2: (60, 160, 255), 3: (255, 160, 60), 4: (200, 140, 220)}
for (v, cc) in [(k, col[k]) for k in (1, 2, 3, 4)] + [('ob', (0, 0, 0))]:
    jj, ii = np.nonzero(cells == 1) if v == 'ob' else np.nonzero(lab == v)
    xh, yh = h['x0'] + (ii + .5) * h['res'], h['y0'] + (jj + .5) * h['res']
    for x, y in zip(hx + c * xh - s * yh, hy + s * xh + c * yh):
        p = w2p(x, y); cv2.rectangle(im, (p[0] - 1, p[1] - 1), (p[0] + 1, p[1] + 1), cc, -1)
im[sm > 0] = (im[sm > 0] * 0.5 + np.array([95, 95, 95])).astype(np.uint8)
rows = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]; rows = [r for r in rows if r['goal'] == gi]
cv2.polylines(im, [np.array([w2p(*r['truth'][:2]) for r in rows], np.int32)], False, (255, 0, 0), 2)
cv2.circle(im, w2p(*rows[0]['goal_w']), 9, (0, 0, 255), 3)
import os
if os.path.exists(lab_p + '.route'):
    rt = np.array(json.load(open(lab_p + '.route')))
    cv2.polylines(im, [np.array([w2p(hx + c * x - s * y, hy + s * x + c * y) for x, y in rt], np.int32)], False, (0, 0, 220), 2)
    # obstacle cells (before softening) the route passes within 5 cm of
    cel = np.frombuffer(open(lab_p + '.cells', 'rb').read(), np.uint8).reshape(h['h'], h['w'])
    for x, y in rt:
        i, j = int((x - h['x0']) / h['res']), int((y - h['y0']) / h['res'])
        if cel[j, i] == 5: cv2.circle(im, w2p(hx + c * x - s * y, hy + s * x + c * y), 6, (0, 0, 255), 2)
cv2.putText(im, f'{out.split("/")[-1]}: grey truth; own regions start orange, goal blue, main green; black own obstacle; blue true track; red goal', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite(out, im); print(out)
