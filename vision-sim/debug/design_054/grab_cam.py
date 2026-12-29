"""grab_cam.py OUT_PREFIX [N] [EVERY_S]: read the twin's head camera straight from the body server's frame
port (127.0.0.1:7901, 4-byte LE length + 640x360 UYVY) and save N frames as PNG, EVERY_S seconds apart.
The rendered frame lies on its side like the real camera; ROT picks the turn that makes it upright."""
import socket, struct, sys, time
import numpy as np, cv2

W, H = 640, 360
out = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
every = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
ROT = cv2.ROTATE_90_CLOCKWISE


def recv(s, k):
    b = bytearray()
    while len(b) < k:
        c = s.recv(k - len(b))
        if not c:
            raise EOFError
        b += c
    return bytes(b)


s = socket.create_connection(("127.0.0.1", 7901), timeout=10)
t_next = 0.0
got = 0
while got < n:
    ln = struct.unpack("<I", recv(s, 4))[0]
    fr = recv(s, ln)
    if time.time() < t_next:
        continue
    t_next = time.time() + every
    bgr = cv2.cvtColor(np.frombuffer(fr, np.uint8).reshape(H, W, 2), cv2.COLOR_YUV2BGR_UYVY)
    cv2.imwrite(f"{out}_{got:03d}_raw.png", bgr)
    cv2.imwrite(f"{out}_{got:03d}.png", cv2.rotate(bgr, ROT))
    got += 1
print("saved", got, "frames to", out + "_*.png")
