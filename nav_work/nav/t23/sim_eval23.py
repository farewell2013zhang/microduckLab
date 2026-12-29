"""t23/sim_eval23.py NET SET [SET ...]: t13e/sim_eval13c.py for T23 prior nets. Same sets, inputs and scores (frames with a mover
>= 20 px at net size), but every frame of a run/scene is fed in sequence: frame f's prior = the net's own calibrated p(moving) at f-2
(chain f % 2, as h2's every-2nd-frame net) carried by the composed sensor steps (prior23.hom); zero at the first two frames.
Plain nets give sim_eval13c's numbers (inputs identical). Extra per set: stopped-mover rows are not separable here (eval sets label
every mover pixel as moving). Out: t23/res_net/sim_NET.json."""
import sys, os, json
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23')
import sim_eval13c as SE
from sim_eval13c import MN, TR, DG, EC, VS, SETS
import prior23 as P
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23/res_net'; os.makedirs(OUT, exist_ok=True)


def load_net(name):
    ck = torch.load(VS / f'models/motion_net/{name}/last.pt', map_location='cpu', weights_only=False)
    m = ck['meta']; ic = m.get('in_ch', MN.IN_CH + 2 * bool(m.get('epi')))
    net = MN.MotionNet(m['width'], boundary=m.get('boundary', False), in_ch=ic); net.load_state_dict(ck['state']); net.eval()
    return net, m


def evalset_all(path, w, h):
    """frames_evalset over ALL frames f >= 1: (x 9ch, truth|None, light, now, Hf) - Hf = net-size homography of the step into f."""
    zf = np.load(path)
    z = {k: zf[k] for k in ('K', 'target_geom', 'noisy', 'clean', 'no_target', 'seg_id', 'seg_type', 'gyro_rel', 'joint_step', 'sensor_normal', 'sensor_height')}
    K = z['K'].copy(); K[:2] *= w / z['noisy'].shape[2]; tg = int(z['target_geom'])
    movers = [tg, tg - 1] if 'rival' in Path(path).stem else [tg]
    small = [cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) for a in z['noisy']]
    for f in range(1, len(z['noisy'])):
        moving = (z['seg_type'][f] == 5) & np.isin(z['seg_id'][f], movers)
        now, prev = small[f], small[f - 1]
        pc, valid = MN.carried(prev, z['gyro_rel'][f], z['joint_step'][f], z['sensor_normal'][f - 1], z['sensor_height'][f - 1], K)
        js = list(range(max(f - EC.LONG_CAP, 0), f + 1))
        frs = [small[j] for j in js]
        stp = [None if j == 0 else (z['gyro_rel'][j], z['joint_step'][j]) for j in js]
        flo = [(z['sensor_normal'][j], float(z['sensor_height'][j])) for j in js]
        pv, R1, t1, n1, h1, past, mid = EC.history_pairs(frs, stp, flo)
        ex = EC.epi_channels(now, pv, R1, t1, n1, h1, K, past, mid)
        x = MN.inputs(now, pc, valid, extra=ex)
        Hf = P.hom(z['gyro_rel'][f], z['joint_step'][f], z['sensor_normal'][f - 1], z['sensor_height'][f - 1], K)
        if not moving.any():
            yield x, None, None, now, Hf; continue
        truth = cv2.resize(moving.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        diff = np.abs(z['clean'][f].astype(np.float32) - z['no_target'][f].astype(np.float32)).max(-1) > DG.LIGHT_DIFF
        light = cv2.resize((diff & ~moving).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        yield x, truth, light, now, Hf


def datagen_all(path, w, h):
    """SE.frames_datagen (epi) + Hf (the scene's sensor step into frame f + 1, as X[f] is frame f + 1)."""
    z = np.load(path); K = z['K_half'].copy(); K[:2] *= w / z['rgb'].shape[2]
    for f, (xt, tr, li, now) in enumerate(SE.frames_datagen(path, w, h, True)):
        fi = f + 1
        yield xt, tr, li, now, P.hom(z['rel'][fi], z['step'][fi], z['normal'][fi - 1], z['height'][fi - 1], K)


def evaluate(net, meta, set_name):
    w, h = meta['w'], meta['h']; cw, pw = np.array(meta['class_weights']), meta['light_pos_weight']; isp = bool(meta.get('prior'))
    if set_name in SETS: paths = sorted((VS / SETS[set_name]).glob('*.npz')); gen = evalset_all
    else:
        lo = 9000 if set_name == 'photo_old' else 9100
        paths = [p for p in sorted((VS / 'data/photo_test').glob('s*.npz')) if lo <= int(p.stem[1:]) < lo + 100]; gen = datagen_all
    rec, fp, fpl = [], [], []; hp, hn = np.zeros(1000), np.zeros(1000); per = {}
    for p in paths:
        r0 = len(rec); last = {0: None, 1: None}; Hs = {}
        for k, (x, truth, light, now, Hf) in enumerate(gen(p, w, h)):
            Hs[k] = Hf; c = k % 2
            if isp:
                pr = P.warp(last[c], Hf @ Hs[k - 1]) if last[c] is not None else np.zeros((h, w), np.float32)
                x = torch.cat([x, torch.from_numpy(pr)[None, None]], 1)
            elif truth is None or truth.sum() < 20:
                continue
            with torch.no_grad(): o = net(x)
            prc, _ = TR.corrected(o[0], o[1], cw, pw)
            last[c] = prc[0, 1].numpy().astype(np.float32)
            if truth is None or truth.sum() < 20: continue
            pm = prc[0, 1].numpy(); pred = prc[0].argmax(0).numpy() == 1
            rec.append(pred[truth].mean()); bg = ~truth
            fp.append(pred[bg].mean()); fpl.append(pred[bg & ~light].mean())
            hp += np.histogram(pm[truth], 1000, (0, 1))[0]; hn += np.histogram(pm[bg], 1000, (0, 1))[0]
        per[p.stem] = round(float(np.mean(rec[r0:])), 3) if len(rec) > r0 else None
    rec, fp, fpl = map(np.array, (rec, fp, fpl))
    return dict(n=int(len(rec)), recall_mean=round(float(rec.mean()), 4), recall_p50=round(float(np.median(rec)), 4),
                flagged_pct=round(float(100 * np.mean(rec > 0.02)), 1), bg_fp_pct=round(float(100 * fp.mean()), 3),
                bg_fp_nolight_pct=round(float(100 * fpl.mean()), 3), ap=round(TR.ap_hist(hp, hn), 4), per_scene=per)


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '2')))
    name = sys.argv[1]; net, meta = load_net(name)
    pth = f'{OUT}/sim_{name}.json'; res = json.load(open(pth)) if os.path.exists(pth) else {}
    for s in sys.argv[2:]:
        if s in res: print('have', s); continue
        res[s] = evaluate(net, meta, s)
        print(name, s, {k: v for k, v in res[s].items() if k != 'per_scene'}, flush=True)
        json.dump(res, open(pth, 'w'), indent=1)
