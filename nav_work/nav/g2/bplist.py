# bplist.py FILE T M: list wrong acceptances / misses (best same-place pair) / right-but-pose-off, prior as bpstat2 (3 m, 60 deg)
import sys, numpy as np
f, T, M = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
P = np.load(f); c, q, j, k, s, n, th, fw, lt, tht, fwt, ltt, ov = P.T
ye = abs((np.degrees(th - tht) + 180) % 360 - 180); keep = np.hypot(fwt, ltt) < 3; s = np.where(ye <= 60, s, -1)
W, Ms, O = [], [], []
for qq in np.unique(q[keep]):
    i = np.where((q == qq) & keep)[0]; b = i[np.argmax(s[i])]; o = i[abs(j[i] - j[b]) > 1]; sec = s[o].max() if len(o) else 0
    if s[b] >= T and s[b] - sec >= M:
        if ov[b] < 0.2: W.append((int(q[b]), int(k[b])))
        elif ye[b] > 5 or np.hypot(fw[b] - fwt[b], lt[b] - ltt[b]) > 0.3: O.append((int(q[b]), int(k[b])))
    elif (ov[i] >= 0.5).any():
        ii = i[ov[i] >= 0.5]; bb = ii[np.argmax(ov[ii])]; Ms.append((int(q[bb]), int(k[bb])))
print('W', ' '.join(f'{a} {b}' for a, b in W)); print('O', ' '.join(f'{a} {b}' for a, b in O)); print('M', ' '.join(f'{a} {b}' for a, b in Ms[::max(1, len(Ms)//6)][:6]))
