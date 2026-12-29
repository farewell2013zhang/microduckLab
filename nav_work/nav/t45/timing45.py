"""t45/timing45.py P_SET: ms per frame of the grow test on 80 standing frames of t42v_l_s218 (M1 Python, 1 thread).
half: 8-lag half-res flows + full-frame tiles + candidate region test (half res); full: 8-lag FULL-res flows of the whole frame +
candidate region test at full res. Prints medians."""
import sys, os, json, time, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t45'); import grow45 as G
PS = G.pset(sys.argv[1] if len(sys.argv) > 1 else ''); tag = 't42v_l_s218'
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
Z = np.load(f'{N}/diag45/out/{tag}.pose45.npz'); T = Z['sim_t']
st = [k for k in range(20, len(T)) if (Z['we'][k - 16:k + 1] < 20).all()][::40][:80]
th, tf = [], []
for k in st:
    for mode in ('half', 'full'):
        L = G.Look(K, PS)
        for j in range(k - 16, k + 1):
            L.push(j, T[j], cv2.cvtColor(cv2.imread(f'{N}/t34/runs/{tag}_frames/{j:06d}.jpg'), cv2.COLOR_BGR2RGB), Z['Re'][j], Z['Ce'][j], k - 16)
        zone = G.zone_from_disk(L.buf[-1][6], 180, 320, 30)
        a = time.perf_counter()
        if mode == 'half':
            L.tiles(); L.region(zone, None, force_s=0.5); th.append((time.perf_counter() - a) * 1000)
        else:
            g = cv2.cvtColor(L.buf[-1][2], cv2.COLOR_RGB2GRAY)
            for lg in L.lags:
                pg = cv2.cvtColor(L.buf[-1 - lg][2], cv2.COLOR_RGB2GRAY)
                pw = cv2.warpPerspective(pg, L.Hrot(lg, 1.0), (360, 640), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); L.dis.calc(g, pw, None)
            L.region(zone, None, force_s=1.0); tf.append((time.perf_counter() - a) * 1000)
print(f'timing frames {len(th)}: half {np.median(th):.1f} ms (p90 {np.percentile(th, 90):.1f}), full {np.median(tf):.1f} ms (p90 {np.percentile(tf, 90):.1f})')
