"""t13c/mps_check.py: one batch (16 samples: 8 sim t7t + 8 twin) through Be7f on CPU and MPS: logits / loss-like grads compared,
plus speed of forward+backward per batch on both devices."""
import sys, time, numpy as np, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import train_t13c as T
import motion_net as MN
VS = T.VS
ps = [str(sorted((VS / 'data/datagen_t7t').glob('s*.npz'))[0])] * 8 + [str(sorted((VS / 'data/twin_t13b').glob('*.npz'))[5])] * 8
items = [(p, 3 + 2 * (i % 8), i, 'train') for i, p in enumerate(ps)]
out = [T._work(a) for a in items]
x = torch.from_numpy(np.stack([o[0] for o in out]).astype(np.float32)).permute(0, 3, 1, 2).contiguous()
ck = torch.load(VS / 'models/motion_net/Be7f/last.pt', map_location='cpu', weights_only=False)
res = {}
for dn in ('cpu', 'mps'):
    dev = torch.device(dn); torch.manual_seed(0)
    net = MN.MotionNet(16, boundary=True, in_ch=x.shape[1]).to(dev); net.load_state_dict(ck['state']); net.train()
    xt = x.to(dev); lg = net(xt)[0]; loss = (lg.float() ** 2).mean(); net.zero_grad(); loss.backward()
    g = torch.cat([p.grad.flatten().cpu() for p in net.parameters() if p.grad is not None])
    t0 = time.time()
    for _ in range(10):
        lg2 = net(xt)[0]; l2 = (lg2 ** 2).mean(); net.zero_grad(); l2.backward()
    if dn == 'mps': torch.mps.synchronize()
    res[dn] = (lg.detach().cpu(), g, (time.time() - t0) / 10)
a, b = res['cpu'], res['mps']
print('logit max abs diff %.2e (scale %.2f), grad rel diff %.2e, sec/batch cpu %.3f mps %.3f' % (
    (a[0] - b[0]).abs().max(), a[0].abs().max(), (a[1] - b[1]).norm() / a[1].norm(), a[2], b[2]))
