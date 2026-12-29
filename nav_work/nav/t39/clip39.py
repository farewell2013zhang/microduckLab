"""t39/clip39.py MOVER_JSON T0 T1 OUT.mp4: old (MOVER_SMOOTH=0) | new mover side by side, rendered from a free camera that follows the
mover (45 deg down, 2.2 m), headless World stepping only the mocap mover with a stand-in duck placed in its way (as mover_test39).
H.264 (avc1). Text: sim time, yaw, yaw change per frame (15 fps)."""
import sys, os, math, time, numpy as np, cv2, subprocess
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src')
from pathlib import Path
os.environ['DUCK_SIM_MOVER'] = sys.argv[1]
from mjlab_microduck.sim import body_server as bs
import mujoco
T0, T1, OUT = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
SC = Path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml')

def run(smooth):
    os.environ['MOVER_SMOOTH'] = '1' if smooth else '0'
    w = bs.World(SC, 1); b = bs.Body(w, 0); w.bodies.append(b); tr = b.trunk; nextput = 10.0
    R = mujoco.Renderer(w.model, 360, 480); cam = mujoco.MjvCamera(); cam.distance = 2.4; cam.elevation = -40
    nst = int(round((1 / 15) / bs.TIMESTEP)); fr = []; prev = None
    while w.data.time < T1:
        for _ in range(nst): w.place_mover(); w.data.time += bs.TIMESTEP
        if w.data.time > nextput and np.hypot(*(w.data.mocap_pos[0][:2] - np.array(w.mover_target or (0, 0)))) > 0.05:
            p0 = w.data.mocap_pos[0]; yv = w.mover_yaw; qx, qy = p0[0] + 0.9 * math.cos(yv), p0[1] + 0.9 * math.sin(yv)
            if w._walkable(qx, qy): w.data.qpos[tr] = qx; w.data.qpos[tr + 1] = qy; nextput = w.data.time + 15.0
        if w.leash_busy: time.sleep(0.002)
        if w.data.time >= T0:
            mujoco.mj_forward(w.model, w.data)
            p = w.data.mocap_pos[0]; cam.lookat[:] = [p[0], p[1], 0.1]; cam.azimuth = 90
            R.update_scene(w.data, cam); img = cv2.cvtColor(R.render(), cv2.COLOR_RGB2BGR)
            y = w.mover_yaw; dy = 0 if prev is None else abs((y - prev + math.pi) % (2 * math.pi) - math.pi); prev = y
            cv2.putText(img, f"{'NEW smooth' if smooth else 'OLD snap'} t={w.data.time:6.2f}s yaw={math.degrees(y):6.1f} d={math.degrees(dy):5.1f}deg/frame", (6, 20), 0, 0.5, (255, 255, 255), 2)
            cv2.putText(img, f"{'NEW smooth' if smooth else 'OLD snap'} t={w.data.time:6.2f}s yaw={math.degrees(y):6.1f} d={math.degrees(dy):5.1f}deg/frame", (6, 20), 0, 0.5, (0, 0, 0), 1)
            fr.append(img)
    return fr

A, B = run(False), run(True); n = min(len(A), len(B))
tmp = OUT + '.raw.mp4'
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 15, (960, 360))
for i in range(n): vw.write(np.hstack([A[i], B[i]]))
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', OUT], check=True); os.remove(tmp)
cv2.imwrite(OUT.replace('.mp4', '_mid.jpg'), np.hstack([A[n // 2], B[n // 2]]))
print('frames', n, OUT)
