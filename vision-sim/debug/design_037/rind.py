"""RINDNet (ICCV 2021) wrapper: four edge maps (reflectance, illumination, normal, depth) for one RGB frame."""
import sys, time, numpy as np, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/models_cache/rindnet_src/RINDNet')
from modeling.rindnet import MyNet
W = '/Users/samsung-pc/MicroduckLab/models_cache/rindnet_weights/rindnet_epoch70.pth.tar'
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
_net = None
def net():
    global _net
    if _net is None:
        _net = MyNet(); _net.load_state_dict(torch.load(W, map_location='cpu', weights_only=False)['state_dict']); _net.eval()
    return _net
def maps(rgb):
    """rgb uint8 HxWx3 -> dict of HxW float maps R, I, N, D. Pads to a multiple of 16."""
    h, w = rgb.shape[:2]; H, Wd = -(-h // 16) * 16, -(-w // 16) * 16
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    x = np.pad(x, ((0, H - h), (0, Wd - w), (0, 0)), mode='reflect')
    with torch.no_grad():
        _, d, n, r, i = net()(torch.from_numpy(x).permute(2, 0, 1)[None])
    f = lambda t: t[0, 0].numpy()[:h, :w] if t.shape[1] == 1 else t[0, -1].numpy()[:h, :w]
    return {'R': f(r), 'I': f(i), 'N': f(n), 'D': f(d)}
if __name__ == '__main__':
    z = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/data/seq036sw2b/tile_fast_s301.npz')
    img = z['noisy'][60]
    for k in range(3):
        t0 = time.time(); m = maps(img); print('s/frame', round(time.time() - t0, 2), {k: (v.shape, float(v.min()), float(v.max())) for k, v in m.items()})
