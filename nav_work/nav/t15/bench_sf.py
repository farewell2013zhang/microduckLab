"""t15/bench_sf.py: per-frame cost of stepfix.refine at 90x160 (cv2 1 thread); run under taskpolicy -c background = E-core proxy."""
import sys, time, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t15'); import stepfix as SF
cv2.setNumThreads(1)
rng = np.random.default_rng(0); a = cv2.GaussianBlur(rng.random((160, 90)).astype(np.float32) * 255, (5, 5), 2); b = np.roll(a, 2, 1)
K = np.array([[108.6, 0, 44.9], [0, 108.6, 79.9], [0, 0, 1.0]]); rel = np.eye(3); stp = np.array([0.01, 0, 0.0]); n = np.array([0, 0.8, 0.6])
for f in (SF.refine, ):
    for _ in range(20): f(a, b, rel, stp, n, 0.2, K)
    t = time.perf_counter(); N = 300
    for _ in range(N): f(a, b, rel, stp, n, 0.2, K)
    print(f'refine (2 rounds, 3 residuals) {1e3*(time.perf_counter()-t)/N:.2f} ms/frame')
t = time.perf_counter()
for _ in range(300): SF.residual(a, b, rel, stp, n, 0.2, K)
print(f'one residual {1e3*(time.perf_counter()-t)/300:.2f} ms')
