"""draw_nr.py LAB RUN.jsonl GOAL OUT.png: route regions (noroute_dbg) + grid kinds + the robot's own track (house frame) for one goal."""
import sys, json, numpy as np, cv2
lab_p, run, gi, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
b = open(lab_p, 'rb').read(); nl = b.index(b'\n'); h = json.loads(b[:nl]); w, hh, res, x0, y0 = h['w'], h['h'], h['res'], h['x0'], h['y0']
lab = np.frombuffer(b[nl + 1:], np.uint8).reshape(hh, w)
cells = np.frombuffer(open(lab_p + '.cells', 'rb').read(), np.uint8).reshape(hh, w)
img = np.full((hh, w, 3), 255, np.uint8)
img[cells == 3] = (200, 200, 200)          # unknown
img[cells == 0] = (235, 235, 235)          # floor (not passable: inflation)
img[lab == 1] = (170, 230, 170)            # main region
img[lab == 2] = (90, 170, 255)             # start's region
img[lab == 3] = (255, 170, 90)
img[lab == 4] = (200, 160, 220)
img[cells == 1] = (40, 40, 40); img[cells == 2] = (200, 0, 200); img[cells == 5] = (0, 140, 255)
rows = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
rows = [r for r in rows if r['goal'] == gi and r['nav'].get('pose_h')]
S = 4; img = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
px = lambda x, y: (int((x - x0) / res * S), int((y - y0) / res * S))
for a, c in zip(rows, rows[1:]):
    cv2.line(img, px(*a['nav']['pose_h'][:2]), px(*c['nav']['pose_h'][:2]), (255, 0, 0), 2)
cv2.circle(img, px(*rows[0]['nav']['pose_h'][:2]), 8, (0, 0, 255), 2)
cv2.circle(img, px(*rows[0]['nav']['goal_h'][:2]), 8, (0, 160, 0), -1)
img = cv2.flip(img, 0)
cv2.putText(img, 'green main region, orange start region, red circle start, blue own track, green dot goal; dark obstacle, orange small', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out, img.shape)
