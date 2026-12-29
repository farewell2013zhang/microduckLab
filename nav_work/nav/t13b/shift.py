"""t13b/shift.py NET B OUT: copy NET with the moving class bias raised by B (more 'moving' at the same weights; as t7t/calib7t)."""
import sys, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import train_motion_net as TR
net, b, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
ck = torch.load(TR.OUT / net / 'last.pt', map_location='cpu', weights_only=False)
k = [k for k in ck['state'] if k.endswith('bias') and ck['state'][k].shape[0] == 5][-1]
ck['state'][k] = ck['state'][k].clone(); ck['state'][k][1] += b
ck['meta'] = dict(ck['meta'], name=out, bias_shift=b, bias_key=k, shift_from=net)
(TR.OUT / out).mkdir(exist_ok=True); torch.save(ck, TR.OUT / out / 'last.pt'); print(out, k, b)
