"""log_cam2.py OUT_DIR [EVERY_S=0.5]: as log_cam.py, plus OUT_DIR/recv.txt "NNNNN received_count local_port" so each saved
frame can be paired with the twin's stamp log (CAM_STAMP_LOG: "reader port, sent count, render count, sim time, render wall")
-> the render time instead of this logger's receive time (which lags by a varying 0-100 ms; 2026-11-28).
Original doc: log the twin's head camera for step G while a run goes on: every EVERY_S an
upright JPEG (quality 90) OUT_DIR/NNNNN.jpg and a line "NNNNN wall_time" in OUT_DIR/index.txt. Pair frames
with the run's jsonl by its "wall" field (truth pose, odometry, MCL estimate). Stops when the twin goes down."""
import os, socket, struct, sys, time
import numpy as np, cv2

W, H = 640, 360
out = sys.argv[1]
every = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
os.makedirs(out, exist_ok=True)


def recv(s, k):
    b = bytearray()
    while len(b) < k:
        c = s.recv(k - len(b))
        if not c:
            raise EOFError
        b += c
    return bytes(b)


s = socket.create_connection(("127.0.0.1", 7901), timeout=30)
idx = open(os.path.join(out, "index.txt"), "a")
rcv = open(os.path.join(out, "recv.txt"), "a"); port = s.getsockname()[1]; got = -1
n, t_next = 0, 0.0
try:
    while True:
        fr = recv(s, struct.unpack("<I", recv(s, 4))[0])
        got += 1
        now = time.time()
        if now < t_next:
            continue
        t_next = now + every
        bgr = cv2.cvtColor(np.frombuffer(fr, np.uint8).reshape(H, W, 2), cv2.COLOR_YUV2BGR_UYVY)
        cv2.imwrite(os.path.join(out, f"{n:05d}.jpg"), cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), [cv2.IMWRITE_JPEG_QUALITY, 90])
        idx.write(f"{n:05d} {now:.3f}\n")
        idx.flush()
        rcv.write(f"{n:05d} {got} {port}\n"); rcv.flush()
        n += 1
except (EOFError, OSError, socket.timeout):
    pass
print("logged", n, "frames to", out)
