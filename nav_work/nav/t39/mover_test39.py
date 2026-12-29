"""T39: headless check of the twin mover (no duck): step the World with the leash mover for N sim seconds, log
pos/yaw every 1/15 s (camera frame), report max per-frame yaw change, max speed, crab (motion vs yaw) stats.
usage: python mover_test39.py MOVER_JSON SECONDS OUT.npz   (env MOVER_SMOOTH=0 for the old mover)"""
import sys, math, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src')
from pathlib import Path
import os
os.environ['DUCK_SIM_MOVER'] = sys.argv[1]
from mjlab_microduck.sim import body_server as bs
import mujoco, time
w = bs.World(Path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml'), 1)
T = float(sys.argv[2]); fr = []
DUCK = os.environ.get('DUCK', '0') == '1'
if DUCK:
    b = bs.Body(w, 0); w.bodies.append(b) if b not in w.bodies else None
    tr = b.trunk; nextput = 10.0
nst = int(round((1 / 15) / bs.TIMESTEP))
k = 0
while w.data.time < T:
    for _ in range(nst):
        w.place_mover(); w.data.time += bs.TIMESTEP  # no physics needed for a mocap box
    if DUCK and w.data.time > nextput and np.hypot(*(w.data.mocap_pos[0][:2] - np.array(w.mover_target or (0, 0)))) > 0.05:
        p0 = w.data.mocap_pos[0]; yv = w.mover_yaw
        qx, qy = p0[0] + 0.9 * math.cos(yv), p0[1] + 0.9 * math.sin(yv)
        if w._walkable(qx, qy):
            w.data.qpos[tr] = qx; w.data.qpos[tr + 1] = qy; nextput = w.data.time + 15.0
    if w.leash_busy:
        time.sleep(0.002)
    p = w.data.mocap_pos[0]; ct = w.mover_target or (p[0], p[1]); fr.append((w.data.time, p[0], p[1], w.mover_yaw, w.mover_mode, ct[0], ct[1], w.data.qpos[tr] if DUCK else 0, w.data.qpos[tr+1] if DUCK else 0))
F = np.array(fr)
dy = np.degrees(np.abs((np.diff(F[:, 3]) + np.pi) % (2 * np.pi) - np.pi))
v = np.hypot(np.diff(F[:, 1]), np.diff(F[:, 2])) * 15
mv = v > 0.1
ang = np.arctan2(np.diff(F[:, 2]), np.diff(F[:, 1]))
crab = np.degrees(np.abs((ang - F[1:, 3] + np.pi) % (2 * np.pi) - np.pi))
crab = np.minimum(crab, 180 - crab)
print(f"frames {len(F)}  moving {mv.sum()}  max yaw/frame {dy.max():.1f} deg  p99 {np.percentile(dy,99):.1f}  jumps>30: {(dy>30).sum()}  "
      f"max speed {v.max():.2f} m/s  crab(moving) p95 {np.percentile(crab[mv],95) if mv.any() else 0:.1f} max {crab[mv].max() if mv.any() else 0:.1f} deg")
offw = np.mean([not w._walkable(x, y) for x, y in F[:, 1:3]]) if 'grid' in w.mover else 0
md = F[1:, 4]
print(f"off-walkable {100*offw:.2f} %  counts waits/detours/through {w.mover_counts}  detour frames {(md==2).sum()} max yaw/frame there {dy[md==2].max() if (md==2).any() else 0:.1f}")
np.savez(sys.argv[3], F=F)
