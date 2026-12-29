"""t7t/calib7t.py REF NET OUT: iteration 2 of T7t - recalibrate NET's moving-class bias (cls.bias[1] += b) so that on the
training-domain validation scenes (datagen 1140-1149, never test material; inputs as train_e7f.py's val: plain noise, epi
channels) its background false-alarm share (calibrated argmax 'moving' on non-mover pixels) equals REF's. Same architecture,
same MACs. Writes models/motion_net/OUT/last.pt (meta notes the shift)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
from multiprocessing import Pool
import train_e7f as TE, train_motion_net as TR, motion_net as MN
torch.set_num_threads(4)


def load(name):
    ck = torch.load(TR.OUT / name / 'last.pt', map_location='cpu', weights_only=False)
    m = ck['meta']; net = MN.MotionNet(m['width'], boundary=True, in_ch=MN.IN_CH + 2); net.load_state_dict(ck['state']); net.eval()
    return ck, net


if __name__ == '__main__':
    ref, name, out = sys.argv[1:4]
    paths = [p for p in sorted(TR.DATA.glob('s*.npz')) if int(p.stem[1:]) in TR.VAL_SEEDS]
    vrng = np.random.default_rng(1)
    items = [(str(p), f, int(vrng.integers(1 << 31)), 'val') for p in paths for f in range(1, TE.nframes(str(p)))]
    with Pool(3) as pool:
        X, C, L, KD, OW = TE.build(pool, items)
    res = {}
    for nm in (ref, name):
        ck, net = load(nm); cw = np.array(ck['meta']['class_weights']); lg = []
        with torch.no_grad():
            for b in range(0, len(X), 64):
                lg.append(net(torch.from_numpy(X[b:b + 64].astype(np.float32)).permute(0, 3, 1, 2).contiguous())[0])
        res[nm] = (torch.cat(lg), cw, ck)
    mov = torch.from_numpy(C == 1); bg = torch.from_numpy((C != 1) & (C != 7))

    def stats(lg, cw, shift):
        l2 = lg.clone(); l2[:, 1] += shift
        p = torch.softmax(l2, 1) / torch.as_tensor(cw, dtype=l2.dtype)[None, :, None, None]
        pred = p.argmax(1) == 1
        return float(pred[bg].float().mean()), float(pred[mov].float().mean())
    fp_ref, rec_ref = stats(res[ref][0], res[ref][1], 0.0)
    fp0, rec0 = stats(res[name][0], res[name][1], 0.0)
    lo, hi = -2.0, 4.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if stats(res[name][0], res[name][1], mid)[0] < fp_ref: lo = mid
        else: hi = mid
    shift = (lo + hi) / 2; fp1, rec1 = stats(res[name][0], res[name][1], shift)
    print(json.dumps(dict(ref=ref, ref_fp=fp_ref, ref_rec=rec_ref, net=name, fp=fp0, rec=rec0, shift=shift, fp_shifted=fp1, rec_shifted=rec1)), flush=True)
    ck = res[name][2]; ck['state']['cls.bias'][1] += shift
    ck['meta'] = dict(ck['meta'], name=out, calib=dict(from_net=name, ref=ref, moving_bias_shift=shift, on='val seeds 1140-1149 bg FP match'))
    d = TR.OUT / out; assert not (d / 'last.pt').exists(); d.mkdir(parents=True, exist_ok=True)
    torch.save(ck, d / 'last.pt'); print(d / 'last.pt')
