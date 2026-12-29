"""t25/time25g.py: E-core proxy cost of the T25 gate alone per net frame (full 360x640 lock mask -> 160x90 INTER_AREA, 5x5 dilate,
warp by a step homography, multiply into P), python/numpy/cv2 1 thread. Prior warp+fuse cost itself: t24/res/time24.txt."""
import time, numpy as np, cv2
cv2.setNumThreads(1)
m = np.zeros((640, 360), np.uint8); cv2.ellipse(m, (180, 400), (60, 90), 0, 0, 360, 1, -1)
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); H = np.array([[1, 0.01, 1.5], [-0.01, 1, 0.5], [1e-5, 0, 1]])
P = np.random.rand(160, 90).astype(np.float32); ts = []
for k in range(3000):
    t0 = time.perf_counter()
    g = (cv2.resize(m * 255, (90, 160), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8); g = cv2.dilate(g, K5).astype(np.float32)
    gw = (cv2.warpPerspective(g, H, (90, 160), flags=cv2.INTER_LINEAR) > 0.5).astype(np.float32); Q = P * gw
    ts.append(time.perf_counter() - t0)
print(f'gate build+warp+mask per net frame: median {1e3*np.median(ts[100:]):.3f} ms, mean {1e3*np.mean(ts[100:]):.3f} ms')
