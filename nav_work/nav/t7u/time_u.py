"""t7u/time_u.py TAG F0 F1: NanoTrack (cv2.TrackerNano, 1 thread) update time per frame, interleaved with the reference h2
net-CPU part (Runner Be7f: pre + epi + post, every 2nd frame as trk_h.py; the forward pass reported apart, it is NPU on
the robot) in the same process so contention shows on both. Nano is initialised from the truth visible-pixel box at
the first visible frame (timing only). Run under taskpolicy -c background for E-core numbers."""
import sys, os, time, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
cv2.setNumThreads(1)
import torch; torch.set_num_threads(1)
from collections import deque
from common import frames, K
from truth import box_mask
from load import RUNS
from motion_net import Runner
import epi_cue as EC
tag, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Z = np.load(f'{RUNS}/{tag}.truth.npz')
def make():
    p = cv2.TrackerNano_Params(); D = '/Users/samsung-pc/MicroduckLab/vision-sim/models/nanotrack/'
    p.backbone = D + 'nanotrack_backbone_sim.onnx'; p.neckhead = D + 'nanotrack_head_sim.onnx'
    return cv2.TrackerNano_create(p)
net = Runner('Be7f'); nt = None
HF, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
tn, ti, tnet, tb, th = [], [], [], [], []
_D = '/Users/samsung-pc/MicroduckLab/vision-sim/models/nanotrack/'
BB = cv2.dnn.readNet(_D + 'nanotrack_backbone_sim.onnx'); HD = cv2.dnn.readNet(_D + 'nanotrack_head_sim.onnx')
_x = cv2.dnn.blobFromImage(np.random.randint(0, 255, (255, 255, 3), np.uint8)); _z = np.random.rand(1, 48, 8, 8).astype(np.float32); prev = None; fp = None; nn = 0
for fr in frames(tag, f0, f1):
    i = fr['i']; bgr = fr['bgr']; rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if nt is None and Z['inview'][i] > 0 and Z['npx'][i] >= 40:
        m = box_mask(bgr); ys, xs = np.nonzero(m)
        nt = make(); t0 = time.perf_counter(); nt.init(bgr, (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))); ti.append(time.perf_counter() - t0)
    elif nt is not None:
        t0 = time.perf_counter(); nt.update(bgr); nt.getTrackingScore(); tn.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); BB.setInput(_x); fx = BB.forward(); tb.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); HD.setInput(_z, 'input1'); HD.setInput(fx, 'input2'); HD.forward(HD.getUnconnectedOutLayersNames()); th.append(time.perf_counter() - t0)
    HF.append(rgb); HS.append(None if fr['gap'] else (fr['rel'], fr['stp'])); HL.append((fr['normal'], fr['height']))
    if prev is not None and nn % 2 == 0:
        past = mid = None
        if len(HF) >= 3 and HS[-1] is not None:
            _a, _b, _c, _d, _e, past, mid = EC.history_pairs(list(HF), list(HS), list(HL))
        t0 = time.perf_counter(); net(rgb, prev, fr['rel'], fr['stp'], fp[0], fp[1], K, past, mid); tnet.append(time.perf_counter() - t0)
    nn += 1; prev = rgb; fp = (fr['normal'], fr['height'])
ms = lambda a: [round(1000 * float(np.percentile(a, q)), 2) for q in (50, 90)]
T = net.timing; cpu = np.array(T['pre']) + np.array(T['post'])   # pre includes epi
r = dict(tag=tag, frames=[f0, f1], nano_update_ms_p50_p90=ms(tn), nano_n=len(tn), nano_init_ms=ms(ti),
         net_cpu_part_ms_p50_p90=ms(cpu), net_cpu_without_py_epi=ms(cpu - np.array(T['epi'])), dnn_backbone255_ms=ms(tb), dnn_head_ms=ms(th), net_pre=ms(T['pre']), net_epi=ms(T['epi']), net_post=ms(T['post']),
         net_total_ms=ms(tnet), net_forward_ms=ms(np.array(tnet) - cpu), net_calls=len(tnet))
print(json.dumps(r))
