"""t57/tt57.py TAG [TAG ..]: truth timing check (T57 step 1). For frames with a big visible mover mask, re-render the seg44 mask with
(a) the MOVER pose sampled at sim_t + dm (robot at the default -6 ms), dm = -120..+120 ms, and (b) the ROBOT (camera) pose at sim_t - 6 ms + dr,
dr = -60..+60 ms (mover at sim_t), and score each mask against the image: mean Lab gradient magnitude on the mask outline (full res, 640x360
portrait). A real truth timing offset shows as a consistent best dm (or dr) != 0 over fast-mover (or fast-turn) frames, flat on slow ones.
Out: logs/tt57_TAG.jsonl (per frame: speed, turn, scores per offset), printed summary. Read-only on all inputs (no seg file written)."""
import os, sys, json
os.environ['SEG44_ZNEAR_M'] = '0.01'; os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, mujoco
import render44 as R
R.ZN = 0.01
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t57'
DM = list(range(-120, 121, 10)); DR = list(range(-60, 61, 10))
EXTRA = {'t54b_l_s271': [532, 538, 1561, 2002, 8827], 't42v_l_s217': [3949]}


def grad(im):
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    g = 0
    for c in range(3): g = g + cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1) ** 2
    return np.sqrt(g)


def outline(mk):
    m = mk.astype(np.uint8); return (cv2.dilate(m, np.ones((3, 3), np.uint8)) - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def main(tag):
    seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
    m, cid = R.build(mv); d = mujoco.MjData(m); mg = m.geom('mover_geom').id
    Z = np.load(f'{N}/diag45/out/{tag}.pose45.npz'); T = Z['sim_t']; S = np.load(f'{N}/t53/seg/{tag}.seg44.npz')
    st, Str, Squ, Sjt = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
    rr = mujoco.Renderer(m, height=R.H, width=R.W); rr.enable_segmentation_rendering()
    npx = S['npx']; sp = Z['tspeed']; wt = np.abs(Z['wt'])
    ok = (npx >= 1500) & (npx <= 60000) & S['pok']
    rng = np.random.default_rng(57)
    fast = np.nonzero(ok & (sp > 0.5))[0]; slow = np.nonzero(ok & (sp < 0.03))[0]; turn = np.nonzero(ok & (sp < 0.03) & (wt > 60))[0]
    pick = lambda a, k: sorted(rng.choice(a, min(k, len(a)), replace=False).tolist()) if len(a) else []
    fr = sorted(set(pick(fast, 60) + pick(slow, 20) + pick(turn, 20) + EXTRA.get(tag, [])))

    def render(i, dr, dm):
        t = T[i] + R.OFF_DEF + dr / 1e3; tc = np.clip(t, st[0], st[-1])
        q = Squ(tc); q /= np.linalg.norm(q); d.qpos[:3] = Str(tc); d.qpos[3:7] = q; d.qpos[7:21] = Sjt(tc)
        tm = T[i] + dm / 1e3
        x, y, yw = np.interp(tm, mt, mx), np.interp(tm, mt, my), np.interp(tm, mt, myaw)
        d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        sg = R.seg_render(rr, d, cid); seg = np.rot90(sg[:, :, 0], R.ROT); typ = np.rot90(sg[:, :, 1], R.ROT)
        return (seg == mg) & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
    out = open(f'{D}/logs/tt57_{tag}.jsonl', 'w')
    for i in fr:
        im = cv2.imread(f'{N}/t53/runs/{tag}_frames/{i:06d}.jpg'); G = grad(im)
        def sc(mk):
            o = outline(mk); return float(G[o].mean()) if o.sum() > 50 else float('nan')
        a = [sc(render(i, 0, dm)) for dm in DM]; b = [sc(render(i, dr, 0)) for dr in DR]
        m0 = R.mask_of(dict(S), i); s0 = sc(m0)
        rec = dict(f=int(i), sp=float(sp[i]), wt=float(wt[i]), npx=int(npx[i]), stored=s0, dm=a, dr=b, extra=i in EXTRA.get(tag, []))
        out.write(json.dumps(rec) + '\n'); out.flush()
    print(tag, 'frames', len(fr), flush=True)


if __name__ == '__main__':
    for t in sys.argv[1:]: main(t)
