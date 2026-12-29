"""Export frames, points and OpenCV's LK results for the Rust LK benchmark (design 042 speed).

python export_frames.py NPZ OUTDIR [N_FRAMES]
frames.bin: u32 n, h, w, then n*h*w u8 (gray, 5x5 Gaussian as the tracker)
pts.bin:    per frame pair (f-1 -> f): u32 m, then m*(x, y, gx, gy) f32 (start in f-1, seed in f = start)
ref.bin:    per pair: m*(x, y, fwd_ok, fb_ok) f32 - OpenCV's forward result (winSize 15, maxLevel 2) and the
            forward-backward check (< 1 px), as lite_tracker._lk; and its time in ms (f32) for the m points
"""
import sys, time, struct
import numpy as np, cv2

npz, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 60
z = np.load(npz)
g = [cv2.GaussianBlur(cv2.cvtColor(z["noisy"][i], cv2.COLOR_RGB2GRAY), (5, 5), 0) for i in range(n)]
h, w = g[0].shape
with open(f"{out}/frames.bin", "wb") as f:
    f.write(struct.pack("<3I", n, h, w))
    for x in g:
        f.write(np.ascontiguousarray(x).tobytes())
P, R = open(f"{out}/pts.bin", "wb"), open(f"{out}/ref.bin", "wb")
for i in range(1, n):
    p = cv2.goodFeaturesToTrack(g[i - 1], 260, 0.01, 3).astype(np.float32)  # ~ bg 150 + target + candidates
    m = len(p)
    t0 = time.perf_counter()
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(g[i - 1], g[i], p, p.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(g[i], g[i - 1], nxt, p.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    ms = (time.perf_counter() - t0) * 1000
    fb = np.linalg.norm((back - p).reshape(-1, 2), axis=1)
    P.write(struct.pack("<I", m))
    P.write(np.concatenate([p.reshape(-1, 2), p.reshape(-1, 2)], 1).astype(np.float32).tobytes())
    R.write(np.concatenate([nxt.reshape(-1, 2), st.reshape(-1, 1), ((st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)).reshape(-1, 1)], 1).astype(np.float32).tobytes())
    R.write(struct.pack("<f", ms))
print("frames", n, "size", w, h)
