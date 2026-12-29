"""seg44/align44.py TAG [TAG..]: alignment check of the seg44 render against the saved twin frames (runs with full *_frames dirs).
Per tag, K frames sampled (seed 44) among frames whose projected box is in the image (truth19 inview) and pose is inside the truth reads:
  (a) full-frame pose check: RGB render of the same pose vs the frame, phase correlation shift (px) and response; at time offsets OFFS ms
  (b) target edge check (render at the default offset render44.OFF_DEF = -6 ms): mask vs box-colour pixels (t7 truth.box_mask) restricted to the mask dilated 15 px; best integer shift
      (|dx|,|dy| <= 8) by IoU, IoU at 0 shift. Misaligned = best shift > 2 px with IoU gain > 0.05, or IoU0 < 0.6 (colour test may fail in shade).
Draws original | overlay (green = mask outline, magenta = box colour) to seg44/draw/: 5 examples per tag + every misaligned frame.
Writes res/align44.txt (per frame rows + summary)."""
import sys, os, json, numpy as np, cv2, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7')
import render44 as R
from load import load
from truth import box_mask
K = int(os.environ.get('K', '60')); OFFS = [float(x) for x in os.environ.get('OFFS', '-12,-9,-6,-3,0,6').split(',')]
DR = f'{N}/seg44/draw'; out = open(f'{N}/seg44/res/align44.txt', 'w')
K15 = np.ones((31, 31), np.uint8)


def render_pair(m, d, cid, rr, rs, mg, T, st, S, mt, mx, my, myaw, i, off):
    t = np.clip(T[i] + off, st[0], st[-1]); q = S[1](t); q /= np.linalg.norm(q)
    d.qpos[:3] = S[0](t); d.qpos[3:7] = q; d.qpos[7:21] = S[2](t)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
    mujoco.mj_forward(m, d)
    rr.update_scene(d, camera=cid); rgb = np.ascontiguousarray(np.rot90(rr.render(), R.ROT)[:, :, ::-1])
    return rgb, None


def best_shift(mk, cm):
    best = (0, 0, 0.0)
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            s = np.roll(np.roll(mk, dy, 0), dx, 1); u = (s | cm).sum(); iou = (s & cm).sum() / max(u, 1)
            if iou > best[2] + 1e-9: best = (dx, dy, iou)
    return best


allrows = []
for tag in sys.argv[1:]:
    D = load(tag, R.RUNS); F = D['F']; Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); T = Z['sim_t']; n = len(T)
    assert np.allclose(F['sim_t'][:n], T)
    seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
    m, cid = R.build(mv); d = mujoco.MjData(m); mg = m.geom('mover_geom').id
    rr = mujoco.Renderer(m, height=R.H, width=R.W); rs = None   # one renderer, segmentation toggled (two renderers garbled the ids)
    st, a, b, c = R.reads(tag); S = (a, b, c); mt, mx, my, myaw = R.mover_track(tag)
    cand = np.nonzero((Z['inview'] > 0) & (T > st[0]) & (T < st[-1]) & (Z['dist'] > 0.3))[0]
    rng = np.random.default_rng(44); sel = np.sort(rng.choice(cand, min(K, len(cand)), replace=False))
    SG = R.main(tag, list(sel))   # masks first, render44's own segmentation renderer (mixing RGB and segmentation renders garbled ids)
    ndraw = 0
    for i in sel:
        bgr = cv2.imread(F['path'][i]); g1 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        win = cv2.createHanningWindow(g1.shape[::-1], cv2.CV_32F); sh = {}
        for o in OFFS:
            rgb, mk = render_pair(m, d, cid, rr, rs, mg, T, st, S, mt, mx, my, myaw, i, o / 1e3)
            g2 = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32); (dx, dy), resp = cv2.phaseCorrelate(g1.copy(), g2.copy(), win)
            sh[o] = (dx, dy, resp, float(np.abs(g1 - g2).mean()))
            if abs(o - R.OFF_DEF * 1e3) < 1e-6: mk0, rgb0 = R.mask_of(SG, i), rgb
        cm = box_mask(bgr) & (cv2.dilate(mk0.astype(np.uint8), K15) > 0)
        row = dict(tag=tag, i=int(i), t=float(T[i]), dist=float(Z['dist'][i]), npx=int(mk0.sum()), cpx=int(cm.sum()),
                   pc={o: [round(v, 3) for v in sh[o]] for o in OFFS})
        if mk0.sum() >= 40:
            iou0 = (mk0 & cm).sum() / max((mk0 | cm).sum(), 1); bx, by, bi = best_shift(mk0, cm)
            row.update(iou0=round(float(iou0), 3), bdx=bx, bdy=by, biou=round(float(bi), 3))
            mis = (np.hypot(bx, by) > 2 and bi - iou0 > 0.05) or iou0 < 0.6
        else:
            mis = cm.sum() >= 40; row.update(iou0=None)
        row['mis'] = bool(mis); allrows.append(row); out.write(json.dumps(row) + '\n')
        if mis or ndraw < 5:
            ndraw += 0 if mis else 1
            ov = bgr.copy(); ov[cm] = (0.5 * ov[cm] + [127, 0, 127]).astype(np.uint8)
            cs, _ = cv2.findContours(mk0.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (0, 255, 0), 2)
            im = np.hstack([bgr, ov, rgb0]); nm = ('mis_' if mis else 'ok_') + f'{tag}_f{i}.jpg'
            cv2.imwrite(f'{DR}/{nm}', cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
# summary
for o in OFFS:
    s = np.array([np.hypot(r['pc'][o][0], r['pc'][o][1]) for r in allrows]); rp = np.array([r['pc'][o][2] for r in allrows]); g = rp > 0.2
    ad = np.array([r['pc'][o][3] for r in allrows])
    out.write(f'# offset {o:+.0f} ms: full-frame shift px (resp>0.2, n={g.sum()}) median {np.median(s[g]):.2f} p90 {np.percentile(s[g], 90):.2f} max {s[g].max():.2f}; mean abs grey diff {ad.mean():.2f}\n')
    print(f'offset {o:+.0f} ms: full-frame shift median {np.median(s[g]):.2f} p90 {np.percentile(s[g], 90):.2f} max {s[g].max():.2f} px (n {g.sum()}), grey diff {ad.mean():.2f}')
E = [r for r in allrows if r.get('iou0') is not None]
sh = np.array([np.hypot(r['bdx'], r['bdy']) for r in E]); i0 = np.array([r['iou0'] for r in E])
msg = (f'target edge: frames with mask>=40 {len(E)} of {len(allrows)}; best-shift px median {np.median(sh):.2f} p90 {np.percentile(sh, 90):.2f} max {sh.max():.1f}; '
       f'IoU0 median {np.median(i0):.2f}; misaligned {sum(r["mis"] for r in allrows)} (drawn as mis_*.jpg)')
out.write('# ' + msg + '\n'); print(msg)
