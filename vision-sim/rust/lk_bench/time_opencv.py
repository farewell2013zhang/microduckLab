"""OpenCV's LK on the same frames and points, single thread (as one robot core), 2 calls per frame pair."""
import sys, time, numpy as np, cv2
cv2.setNumThreads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
d = sys.argv[1]
f = open(f"{d}/frames.bin", "rb"); n, h, w = np.frombuffer(f.read(12), np.uint32)
G = np.frombuffer(f.read(), np.uint8).reshape(n, h, w)
P = open(f"{d}/pts.bin", "rb"); T = []; B = []
for _ in range(3):
    P.seek(0)
    for i in range(1, n):
        m = int(np.frombuffer(P.read(4), np.uint32)[0]); a = np.frombuffer(P.read(m * 16), np.float32).reshape(m, 4)
        p = np.ascontiguousarray(a[:, :2]).reshape(-1, 1, 2)
        t0 = time.perf_counter()
        nx, st, _ = cv2.calcOpticalFlowPyrLK(G[i - 1], G[i], p, p.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        cv2.calcOpticalFlowPyrLK(G[i], G[i - 1], nx, p.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        T.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); cv2.buildOpticalFlowPyramid(G[i], (15, 15), 2); B.append((time.perf_counter() - t0) * 1000)
print(f"OpenCV threads={cv2.getNumThreads()}: 2 LK calls (4 pyramid builds) {np.median(T):.2f} ms; one pyramid build {np.median(B):.2f} ms")
