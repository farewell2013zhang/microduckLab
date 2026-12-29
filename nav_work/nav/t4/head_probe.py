"""t4/head_probe.py OUT.jsonl: measure the twin's head yaw response (design 055 T4 task 1).

Sends robot.head (head_pitch 0.3) at 50 Hz with a scripted head_yaw, plus robot.move for the walking parts, and
records robot.state (joints / targets / velocities of head_yaw = index 7, frames.tof quat, odom yaw) and the body
server truth (trunk yaw) at every state message.
"""
import json, math, socket, sys, threading, time

D = f"{__import__('os').environ['HOME']}/.cache/duck-sim"
out = open(sys.argv[1], "w")
lock = threading.Lock()
cur = {"yaw": 0.0, "vx": 0.0, "vyaw": 0.0, "phase": "init"}


def yaw_of(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def reader():
    s = socket.socket(socket.AF_UNIX); s.connect(f"{D}/duck-a.sock")
    s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe", "params": {"hz": 50}}) + "\n").encode())
    b = socket.socket(); b.connect(("127.0.0.1", 7801)); bf = b.makefile("rw")
    bf.write(json.dumps({"op": "hello", "protocol": 1, "joints": 15}) + "\n"); bf.flush(); bf.readline()
    f = s.makefile()
    for l in f:
        try:
            v = json.loads(l)
        except Exception:
            continue
        if v.get("method") != "robot.state":
            continue
        p = v["params"]
        bf.write('{"op":"read"}\n'); bf.flush(); tv = json.loads(bf.readline())
        with lock:
            c = dict(cur)
        rec = {"wall": time.time(), "t": p.get("t"), "sim": tv.get("sim_time"), "cmd": c,
               "j": p["joints"][7] if p.get("joints") else None, "tgt": p["targets"][7] if p.get("targets") else None,
               "vel": p["velocities"][7] if p.get("velocities") else None, "head": p.get("head"),
               "tofq": p["frames"]["tof"]["quat"], "tof_yaw": yaw_of(p["frames"]["tof"]["quat"]),
               "odom_yaw": p["odom"]["yaw"], "truth_yaw": yaw_of(tv["imu"]["quat"]), "trunk": tv["trunk"],
               "fallen": p["safety"]["fallen"], "policy": p.get("policy")}
        out.write(json.dumps(rec) + "\n")


threading.Thread(target=reader, daemon=True).start()
cs = socket.socket(socket.AF_UNIX); cs.connect(f"{D}/duck-a.sock")


def hold(phase, dur, yawf, vx=0.0, vyaw=0.0):
    t0 = time.time()
    while time.time() - t0 < dur:
        tt = time.time() - t0
        y = yawf(tt) if callable(yawf) else yawf
        with lock:
            cur.update(yaw=y, vx=vx, vyaw=vyaw, phase=phase)
        cs.sendall((json.dumps({"jsonrpc": "2.0", "method": "robot.move", "params": {"vx": vx, "vy": 0.0, "vyaw": vyaw}}) + "\n"
                    + json.dumps({"jsonrpc": "2.0", "method": "robot.head", "params": {"neck_pitch": 0.0, "head_pitch": 0.3, "head_yaw": y, "head_roll": 0.0}}) + "\n").encode())
        time.sleep(0.02)


hold("rest", 3, 0.0)
for y in [0.5, 1.0, 1.4, 1.7, 2.5, -1.7, 0.0]:
    hold(f"step{y}", 3, y)
hold("big+", 3, 1.4); hold("big-", 3, -1.4); hold("big0", 3, 0.0)
for fq in [0.25, 0.5, 1.0]:
    hold(f"sine{fq}", 8, lambda tt, fq=fq: 0.8 * math.sin(2 * math.pi * fq * tt))
hold("walk0", 6, 0.0, vx=0.3)
hold("walk+1", 8, 1.0, vx=0.3)
hold("walk-1.4", 8, -1.4, vx=0.3)
hold("stand", 3, 0.0)
hold("turn+head-1", 6, -1.0, vyaw=0.8)
hold("turn+head0", 6, 0.0, vyaw=0.8)
hold("end", 2, 0.0)
time.sleep(0.3)
out.flush()
print("done")
