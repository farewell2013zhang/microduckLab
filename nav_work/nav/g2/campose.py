# campose.py: camera pose in the trunk frame at STAND + head_pitch 0.3, with the twin's 180 deg fix; renders frames at
# the truth pose of a few stored frames next to the stored frame, to check the geometry.
import mujoco, numpy as np, json, math, cv2, sys
D='/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/'
m = mujoco.MjModel.from_xml_path(D+'scene_apartment.xml'); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key('STAND').id)
d.qpos[m.joint('head_pitch').qposadr[0]] = 0.3
c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'head_camera')
fx = np.zeros(4); mujoco.mju_mulQuat(fx, m.cam_quat[c], np.array([0,1.,0,0])); m.cam_quat[c] = fx
def place(x, y, yaw, z=None):
    d.qpos[0:2] = x, y
    if z is not None: d.qpos[2] = z
    d.qpos[3:7] = math.cos(yaw/2), 0, 0, math.sin(yaw/2)
    mujoco.mj_forward(m, d)
place(0, 0, 0)
tb = m.body('trunk_base').id
print('trunk z', d.xpos[tb], 'cam pos', d.cam_xpos[c])
R = d.cam_xmat[c].reshape(3,3)  # columns: cam x (right), y (up), -z view
view = -R[:,2]; print('view dir', view, 'pitch down deg', math.degrees(math.asin(-view[2])), 'cam x', R[:,0], 'cam y', R[:,1])
print('fovy', m.cam_fovy[c])
np.savez('campose.npz', pos=d.cam_xpos[c], R=R, trunkz=d.qpos[2])
if len(sys.argv) > 1:
    seed = int(sys.argv[1]); NAV='/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav'
    CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
    Rr = [json.loads(l) for l in open(f'{NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
    wall = np.array([r['wall'] for r in Rr]); idx = [l.split() for l in open(f'{CAM}/index.txt')]
    rend = mujoco.Renderer(m, height=360, width=640); rows = []
    for n, w in idx[50::150][:5]:
        t = Rr[int(np.argmin(abs(wall-float(w))))]['truth']; place(*t[:3])
        rend.update_scene(d, camera=c); im = cv2.rotate(rend.render()[:,:,::-1], cv2.ROTATE_90_CLOCKWISE)
        rows.append(np.hstack([cv2.imread(f'{CAM}/{n}.jpg'), im]))
    cv2.imwrite(f'render_check_s{seed}.jpg', np.vstack([np.hstack(rows[:3]), np.hstack(rows[2:5])]) if len(rows)==5 else np.hstack(rows))
