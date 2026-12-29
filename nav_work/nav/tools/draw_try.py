"""draw_try.py RUN.jsonl OUT.png [X0 Y0 X1 Y1]: eval_explore drawing + look/try goals: try truth path blue, look stand
orange, passage (look_at) magenta cross, beyond cyan; optional crop (world m)."""
import sys, json, numpy as np, cv2
EVP = '/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py'
run, out = sys.argv[1], sys.argv[2]; crop = list(map(float, sys.argv[3:7])) if len(sys.argv) > 6 else None
sys.argv = [EVP, run, out]
g_ = {'__file__': EVP, '__name__': 'x'}; exec(open(EVP).read(), g_)
im, P_, Rm, t, R, E = g_['im'], g_['P_'], g_['Rm'], g_['t'], g_['R'], g_['E']
W = lambda q: Rm @ np.array(q[:2]) + t
for e in E:
    if 'target' not in e or e.get('kind') not in ('look', 'try'):
        continue
    gk = e['goal']; rr = [r for r in R if r.get('goal') == gk]
    if rr:
        pts = np.array([P_(*r['truth'][:2]) for r in rr], np.int32)
        cv2.polylines(im, [pts], False, (255, 0, 0) if e['kind'] == 'try' else (0, 140, 255), 2)
    if e.get('look_at'):
        cv2.drawMarker(im, P_(*W(e['look_at'])), (200, 0, 200), cv2.MARKER_CROSS, 14, 2)
    if e.get('try'):
        cv2.circle(im, P_(*W(e['try']['beyond'])), 5, (255, 200, 0), 2)
        cv2.putText(im, f"try gap {e['try']['gap']*100:.0f}cm", P_(*W(e['look_at'])), 0, 0.4, (200, 0, 200), 1)
if crop:
    (a, b), (c, d) = P_(crop[0], crop[3]), P_(crop[2], crop[1])
    im = cv2.resize(im[b:d, a:c], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
cv2.imwrite(out, im)
