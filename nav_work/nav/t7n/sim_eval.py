"""t7n/sim_eval.py NET SET [SET ...]: design 055 T7n - net-level scores on never-trained vision-sim domains.
SET: seq | held | real  (eval_motion_net.py's 40 runs: data/seq039bTF, held039bTF, spd_realU; noisy frames as recorded)
     photo_old | photo_gen  (data/photo_test s9000-9099 / s9100-9199: REAL photographic textures, test only; clean
     renders + the training noise model with a fixed rng, as train_motion_net.augment)
Per frame with a mover in view (>= 20 px at the net's 90x160): recall = share of mover pixels called moving (calibrated
argmax), flagged = recall > 2 %, bg FP = share of non-mover pixels called moving (and the same excluding the movers'
light = shadows / reflections), moving AP (threshold-free). Out: t7n/res/sim_NET.json (merged per SET)."""
import sys, os, json, glob
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import motion_net as MN, train_motion_net as TR, datagen as DG
torch.set_num_threads(2)
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim')
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n/res'
SETS = {'seq': 'data/seq039bTF', 'held': 'data/held039bTF', 'real': 'data/spd_realU'}


def load_net(name):
    ck = torch.load(VS / f'models/motion_net/{name}/last.pt', map_location='cpu', weights_only=False)
    m = ck['meta']; net = MN.MotionNet(m['width'], boundary=m.get('boundary', False)); net.load_state_dict(ck['state']); net.eval()
    return net, m


def frames_evalset(path, w, h):
    zf = np.load(path)
    z = {k: zf[k] for k in ('K', 'target_geom', 'noisy', 'clean', 'no_target', 'seg_id', 'seg_type', 'gyro_rel', 'joint_step', 'sensor_normal', 'sensor_height')}
    K = z['K'].copy(); K[:2] *= w / z['noisy'].shape[2]; tg = int(z['target_geom'])
    movers = [tg, tg - 1] if 'rival' in Path(path).stem else [tg]
    for f in range(1, len(z['noisy'])):
        moving = (z['seg_type'][f] == 5) & np.isin(z['seg_id'][f], movers)
        if not moving.any(): continue
        now = cv2.resize(z['noisy'][f], (w, h), interpolation=cv2.INTER_AREA); prev = cv2.resize(z['noisy'][f - 1], (w, h), interpolation=cv2.INTER_AREA)
        pc, valid = MN.carried(prev, z['gyro_rel'][f], z['joint_step'][f], z['sensor_normal'][f - 1], z['sensor_height'][f - 1], K)
        x = MN.inputs(now, pc, valid)
        truth = cv2.resize(moving.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        diff = np.abs(z['clean'][f].astype(np.float32) - z['no_target'][f].astype(np.float32)).max(-1) > DG.LIGHT_DIFF
        light = cv2.resize((diff & ~moving).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        yield x, truth, light, now


def frames_datagen(path, w, h):
    X, C, L = TR.scene_frames(path, (h, w))
    rng = np.random.default_rng(int(Path(path).stem[1:]))
    for f in range(len(X)):
        xt = TR.augment(X[f:f + 1], rng)
        yield xt, C[f] == 1, L[f] == 1, (xt[0, :3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def evaluate(net, meta, set_name, draw=None):
    w, h = meta['w'], meta['h']
    cw, pw = np.array(meta['class_weights']), meta['light_pos_weight']
    if set_name in SETS:
        paths = sorted((VS / SETS[set_name]).glob('*.npz')); gen = frames_evalset
    else:
        lo = 9000 if set_name == 'photo_old' else 9100
        paths = [p for p in sorted((VS / 'data/photo_test').glob('s*.npz')) if lo <= int(p.stem[1:]) < lo + 100]; gen = frames_datagen
    rec, fp, fpl = [], [], []
    hp, hn = np.zeros(1000), np.zeros(1000)
    per = {}
    for p in paths:
        r0 = len(rec)
        for k, (x, truth, light, now) in enumerate(gen(p, w, h)):
            if truth.sum() < 20: continue
            with torch.no_grad(): o = net(x)
            pr, _ = TR.corrected(o[0], o[1], cw, pw)
            pm = pr[0, 1].numpy(); pred = pr[0].argmax(0).numpy() == 1
            rec.append(pred[truth].mean()); bg = ~truth
            fp.append(pred[bg].mean()); fpl.append(pred[bg & ~light].mean())
            hp += np.histogram(pm[truth], 1000, (0, 1))[0]; hn += np.histogram(pm[bg], 1000, (0, 1))[0]
            if draw is not None and (p.stem, k) in draw:
                draw[(p.stem, k)] = (now, pred, truth)
        per[p.stem] = round(float(np.mean(rec[r0:])), 3) if len(rec) > r0 else None
    rec, fp, fpl = map(np.array, (rec, fp, fpl))
    return dict(n=int(len(rec)), recall_mean=round(float(rec.mean()), 4), recall_p50=round(float(np.median(rec)), 4),
                flagged_pct=round(float(100 * np.mean(rec > 0.02)), 1), bg_fp_pct=round(float(100 * fp.mean()), 3),
                bg_fp_nolight_pct=round(float(100 * fpl.mean()), 3), ap=round(TR.ap_hist(hp, hn), 4), per_scene=per)


if __name__ == '__main__':
    name = sys.argv[1]; net, meta = load_net(name)
    pth = f'{OUT}/sim_{name}.json'; res = json.load(open(pth)) if os.path.exists(pth) else {}
    for s in sys.argv[2:]:
        res[s] = evaluate(net, meta, s)
        print(name, s, {k: v for k, v in res[s].items() if k != 'per_scene'}, flush=True)
        json.dump(res, open(pth, 'w'), indent=1)
