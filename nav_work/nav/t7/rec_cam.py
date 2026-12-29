"""t7/rec_cam.py OUTDIR [QUALITY=92]: design 055 T7 camera recorder (sidecar to a twin run).
Reads the head camera (port 7901, like g11/vmh_live.py) as its own reader; every received frame gets a row in
OUTDIR/index.txt: "port sent saved_idx recv_mono_ns recv_wall_ns crc" (saved_idx -1 = byte-identical to the previous
frame: the same render sent twice, not saved). New frames are saved upright (360x640) as OUTDIR/NNNNNN.jpg.
The render sim time of each sent frame is in the twin's CAM_STAMP_LOG ("port sent render sim_t wall"), keyed by
(port, sent). CLOCK_MONOTONIC is the clock robotd's t_ns uses."""
import os, sys, socket, struct, time, zlib
import numpy as np, cv2

OUT = sys.argv[1]; Q = int(sys.argv[2]) if len(sys.argv) > 2 else 92
os.makedirs(OUT, exist_ok=True)
W, H = 640, 360


def recv(sk, k):
    b = bytearray()
    while len(b) < k:
        c = sk.recv(k - len(b))
        if not c: raise EOFError
        b += c
    return bytes(b)


sk = None
for _ in range(120):
    try:
        sk = socket.create_connection(("127.0.0.1", 7901), timeout=30); break
    except OSError:
        time.sleep(1)
port = sk.getsockname()[1]
idx = open(f'{OUT}/index.txt', 'a'); sent = -1; n = 0; last = None
try:
    while True:
        fr = recv(sk, struct.unpack("<I", recv(sk, 4))[0]); sent += 1
        tm, tw = time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.time_ns()
        c = zlib.crc32(fr)
        if c == last:
            idx.write(f'{port} {sent} -1 {tm} {tw} {c}\n'); continue
        last = c
        bgr = cv2.rotate(cv2.cvtColor(np.frombuffer(fr, np.uint8).reshape(H, W, 2), cv2.COLOR_YUV2BGR_UYVY), cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite(f'{OUT}/{n:06d}.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, Q])
        idx.write(f'{port} {sent} {n} {tm} {tw} {c}\n'); n += 1
        if n % 150 == 0: idx.flush()
except (EOFError, OSError, socket.timeout):
    pass
idx.close()
print('rec_cam', n, 'frames saved,', sent + 1, 'received')
