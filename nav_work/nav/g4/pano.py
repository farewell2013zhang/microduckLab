"""pano.py SEED SPIN [SPIN2]: stitched spin panorama (odometry heading, 0.25 deg/px, CCW to the left, world-truth bearing
at the top axis), the spin's landmarks as coloured ticks (L|R colour), rows above/below the horizon. Out pano_sSEED_SPIN.jpg."""
import sys, math, numpy as np, cv2
sys.argv_ = sys.argv; seed = int(sys.argv[1]); sps = [int(x) for x in sys.argv[2:]]
sys.argv = ['lm.py']
exec(open('lm.py').read().split('rows = []')[0])
fr = frames(seed); sp = spins(fr)
DPP = 0.25; NP = int(360 / DPP); outs = []
for si in sps:
    a, b = sp[si]
    off = float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
    pan = np.zeros((320, NP, 3), np.uint8)
    for k in range(a, b + 1):
        im = cv2.resize(cv2.imread(fr[k][0]), (180, 320))
        for c in range(180):
            az = fr[k][2][2] + off - math.atan((c * 2 - 179.5) / F)
            x = int(((180 - math.degrees(wrap(az))) / DPP)) % NP  # world bearing 180 at the left
            pan[:, x] = im[:, c]
    m = spin_marks(fr, a, b)
    for e in m:
        x = int(((180 - math.degrees(wrap(e['b'] + off))) / DPP)) % NP
        cv2.line(pan, (x, e['top'] // 2), (x, e['bot'] // 2), (0, 0, 255), 1)
    for dg in range(-180, 181, 45):
        x = int((180 - dg) / DPP) % NP
        cv2.putText(pan, str(dg), (x + 2, 14), 0, 0.45, (255, 255, 255), 1)
    cv2.line(pan, (0, 160), (NP, 160), (255, 255, 0), 1)
    pos = np.mean([fr[k][1][:2] for k in range(a, b + 1)], 0)
    cv2.putText(pan, f's{seed} spin {si} at ({pos[0]:.2f},{pos[1]:.2f}), {len(m)} landmarks (red), world bearing axis, cyan = horizon', (5, 310), 0, 0.5, (255, 255, 255), 1)
    outs.append(pan)
cv2.imwrite(f'pano_s{seed}_{"_".join(map(str, sps))}.jpg', cv2.resize(np.vstack(outs), None, fx=0.75, fy=0.75))
print(f'pano_s{seed}_{"_".join(map(str, sps))}.jpg')
