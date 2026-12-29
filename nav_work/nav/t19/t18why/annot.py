# Camera frames of t18 runs are deleted; re-use t18 original|result jpgs (draw17: frames a-6, a, a+10; green = truth mover,
# red = lock) and add a text strip: lock id, trust [n_net, strong, trusted], CONF state (observe = CONF gate), path,
# camera yaw rate (truth), nav act, wrong-type label. Out t19/t18why/draw/.
import json, bisect, numpy as np, cv2, os, re
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/t18why/draw'
J = [('relock_t18x_l_s109_f7061_vw11_n96.jpg', 'B relock: id96 path switch onto floor patch while turning'),
     ('relock_t18x_l_s109_f7163_vw32_n86.jpg', 'B relock: id96 path switch, trusted at once'),
     ('slide_t18x_l_s109_f10010_vw33_n56.jpg', 'B slide/switch: id145 chain lock 28/50 strong'),
     ('slide_t18x_l_s109_f4428_vw34_n62.jpg', 'B slide: memory+chain relock, 7/8 strong'),
     ('fresh_t18x_l_s109_f5407_vw6_n58.jpg', 'B fresh: memory relock trusted at birth (chain)'),
     ('fresh_t18x_l_s109_f8374_vw8_n12.jpg', 'B fresh: memory relock trusted at birth (chain)'),
     ('slide_t18x_l_s112_f8120_vw12_n14.jpg', 'A pre-fall: id133 at stairwell edge'),
     ('fresh_t18x_l_s112_f8396_vw13_n83.jpg', 'A pre-fall: id137 at stairwell edge')]
cache = {}
def run(tag):
    if tag not in cache:
        K = [json.loads(l) for l in open(f'{N}/runs/{tag}.trk_live.jsonl')]
        R = [json.loads(l) for l in open(f'{N}/runs/{tag}.jsonl') if '"d_odom"' in l[:20000]]; R = [d for d in R if d.get('sim_t')]
        Z = np.load(f'{N}/runs/{tag}.truth.npz'); n = len(K); cy = np.unwrap(Z['cyaw'][:n]); t = Z['sim_t'][:n]
        cache[tag] = (K, R, [d['sim_t'] for d in R], np.degrees(np.gradient(cy, t)), np.load(f'{N}/frames_{tag}_live_v.npz'))
    return cache[tag]
for fn, lab in J:
    m = re.match(r'\w+?_(t18\w_l_s\d+)_f(\d+)_', fn); tag, a = m.group(1), int(m.group(2))
    K, R, ts, rate, F = run(tag); im = cv2.imread(f'{N}/draw/wrong_types_live_t18x/{fn}')
    lines = [f'{tag} {lab}']
    for j in (max(0, a - 6), a, a + 10):
        k = K[j]; d = R[min(bisect.bisect_left(ts, k['sim_t']), len(R) - 1)]; fo = d.get('follow') or {}
        conf = 'CONF-observe' if k['st'] == 'observe' else ('track(CONF ok)' if k['st'] == 'track' else k['st'])
        lines.append(f"f{j} t{k['sim_t']:.1f} id{k.get('id')} {conf} tr={k.get('tr')} path={k.get('path')} on={bool(F['on'][j])} camyaw {rate[j]:+.0f}deg/s act={fo.get('act')}")
    strip = np.full((16 * len(lines) + 6, im.shape[1], 3), 255, np.uint8)
    for i, s in enumerate(lines): cv2.putText(strip, s[:118], (3, 13 + 16 * i), 0, 0.36, (0, 0, 0), 1)
    out = f'{O}/{fn[:-4]}_annot.jpg'; cv2.imwrite(out, np.vstack([strip, im]), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(out)
