# camfit.py SEED N: for N stored frames, fit trunk (dx,dy,dyaw,z,pitch,roll) around the logged truth pose so the
# MuJoCo render matches the stored JPEG (colour difference on 1/4-size blurred images). Prints fitted params.
import mujoco, numpy as np, json, math, cv2, sys, time

class _R: pass
def minimize(f, x0, method=None, options=None, step=(0.03, 0.03, 0.05, 0.02, 0.08, 0.05)):
    # plain Nelder-Mead (no scipy in the venv)
    n = len(x0); S = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    F = [f(x) for x in S]; nf = n + 1
    while nf < options.get('maxfev', 600):
        o = np.argsort(F); S = [S[i] for i in o]; F = [F[i] for i in o]
        if F[-1] - F[0] < 1e-3: break
        cen = np.mean(S[:-1], 0); xr = cen + (cen - S[-1]); fr = f(xr); nf += 1
        if fr < F[0]:
            xe = cen + 2 * (cen - S[-1]); fe = f(xe); nf += 1
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]: S[-1], F[-1] = xr, fr
        else:
            xc = cen + 0.5 * (S[-1] - cen); fc = f(xc); nf += 1
            if fc < F[-1]: S[-1], F[-1] = xc, fc
            else:
                S = [S[0]] + [S[0] + 0.5 * (x - S[0]) for x in S[1:]]; F = [F[0]] + [f(x) for x in S[1:]]; nf += n
    r = _R(); i = int(np.argmin(F)); r.x, r.fun = S[i], F[i]; return r
D='/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/'
NAV='/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav'
m = mujoco.MjModel.from_xml_path(D+'scene_apartment.xml'); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key('STAND').id); d.qpos[m.joint('head_pitch').qposadr[0]] = 0.3
c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'head_camera')
fx = np.zeros(4); mujoco.mju_mulQuat(fx, m.cam_quat[c], np.array([0,1.,0,0])); m.cam_quat[c] = fx
rend = mujoco.Renderer(m, height=90, width=160)
import os; FAST = os.environ.get('CAMFIT_FAST', '1') == '1'  # no shadows/reflections: 3x faster render
def quat(yaw, pitch, roll):
    q = np.zeros(4); r = np.zeros(9)
    # world R = Rz(yaw) Ry(pitch) Rx(roll)
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Rm = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr], [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
    mujoco.mju_mat2Quat(q, Rm.ravel()); return q
def render(t, p):
    dx, dy, dyaw, z, pitch, roll = p
    d.qpos[0:3] = t[0]+dx, t[1]+dy, z; d.qpos[3:7] = quat(t[2]+dyaw, pitch, roll)
    mujoco.mj_forward(m, d); rend.update_scene(d, camera=c)
    if FAST:
        for fl in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION): rend.scene.flags[fl] = 0
    return cv2.rotate(rend.render()[:, :, ::-1], cv2.ROTATE_90_CLOCKWISE).astype(np.float32)
def camstate():
    return d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy()
if __name__ == '__main__':
    seed, N = int(sys.argv[1]), int(sys.argv[2])
    CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
    Rr = [json.loads(l) for l in open(f'{NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
    wall = np.array([r['wall'] for r in Rr]); idx = [l.split() for l in open(f'{CAM}/index.txt')]
    out = []
    for n, w in idx[20::max(1, len(idx)//N)][:N]:
        k = int(np.argmin(abs(wall-float(w)))); t = Rr[k]['truth']
        img = cv2.GaussianBlur(cv2.resize(cv2.imread(f'{CAM}/{n}.jpg'), (90, 160), interpolation=cv2.INTER_AREA).astype(np.float32), (5, 5), 0)
        f = lambda p: float(np.mean(abs(cv2.GaussianBlur(render(t, p), (5, 5), 0) - img)))
        best = None
        for p0 in ([0, 0, 0, 0.12, 0.0, 0], [0, 0, 0, 0.12, 0.15, 0], [0, 0, 0, 0.12, -0.15, 0]):
            r = minimize(f, p0, method='Powell', options={'xtol': 1e-3, 'ftol': 1e-3, 'maxfev': 600})
            if best is None or r.fun < best.fun: best = r
        f0 = f([0, 0, 0, 0.12, 0, 0]); p = best.x; render(t, p); pos, R = camstate()
        view = -R[:, 2]
        out.append((int(n), *p, best.fun, f0, pos[2], math.degrees(math.asin(-view[2]))))
        print(f'{n} dt {wall[k]-float(w):+.2f} fit dx {p[0]:+.3f} dy {p[1]:+.3f} dyaw {math.degrees(p[2]):+5.1f} z {p[3]:.3f} pitch {math.degrees(p[4]):+5.1f} roll {math.degrees(p[5]):+5.1f} | err {best.fun:.1f} (stand {f0:.1f}) cam h {pos[2]:.3f} down {out[-1][-1]:.1f}deg', flush=True)
    np.save(f'camfit_s{seed}.npy', np.array(out))
