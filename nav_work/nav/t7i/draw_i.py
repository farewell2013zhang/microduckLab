"""t7i/draw_i.py N TAG:MODE ...: N longest 'after a true lock, mover hidden, prediction > 10 deg off' runs (one per clip),
at the run's middle. original | result: red cross / arrow at the border = tracker point (the world-predicted coast point
when coasting), green = true mover centre projection; text = bearing error, hidden time, coasting or measuring a blob.
Out t7i/draw/predfail_TAG_fI.jpg."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, RUNS
N = int(sys.argv[1]); cand = []
for a in sys.argv[2:]:
    tag, mode = a.split(':')
    z = np.load(f'frames_{tag}_{mode}.npz'); bad = z['trk'] & ~z['vis'] & z['after'] & ~(z['herr'] <= 10)
    i = 0; n = len(bad)
    while i < n:
        if bad[i]:
            j = i
            while j < n and bad[j]: j += 1
            cand.append((j - i, tag, mode, (i + j) // 2)); i = j
        else: i += 1
def mark(im, x, y, col):
    if np.isfinite(x) and 0 <= x < 360 and 0 <= y < 640: cv2.drawMarker(im, (int(x), int(y)), col, cv2.MARKER_CROSS, 26, 3)
    elif np.isfinite(x):
        cx, cy = 180, 320; d = np.array([x - cx, y - cy]); d = d / max(np.abs(d / [170, 310]).max(), 1e-9)
        cv2.arrowedLine(im, (int(cx + 0.8 * d[0]), int(cy + 0.8 * d[1])), (int(cx + d[0]), int(cy + d[1])), col, 3, tipLength=0.4)
cand.sort(reverse=True); seen = set(); out = []
for dur, tag, mode, i in cand:
    if tag in seen or len(out) >= N: continue
    seen.add(tag)
    D = load(tag); Z = np.load(f'{RUNS}/{tag}.truth.npz'); z = np.load(f'frames_{tag}_{mode}.npz')
    K = json.loads(open(f'{RUNS}/{tag}.trk_{mode}.jsonl').readlines()[i])
    im = cv2.imread(D['F']['path'][i]); r = im.copy()
    mark(r, Z['pu'][i] if Z['front'][i] > 0 else np.nan, Z['pv'][i], (0, 255, 0)); mark(r, z['u'][i], z['v'][i], (0, 0, 255))
    for k_, s in enumerate([f'{tag} f{i} {mode[-3:]}', f'err {z["herr"][i]:.0f}deg hidden {z["since"][i]:.1f}s run {dur / 16.67:.1f}s',
                            f'{"coast(world)" if K["misses"] > 0 else "measuring blob"} miss {K["misses"]} {K["path"]}',
                            f'trk u,v {z["u"][i]:.0f},{z["v"][i]:.0f}', f'mover d {Z["dist"][i]:.1f}m v {Z["speed"][i]:.2f}']):
        cv2.putText(r, s, (4, 16 + 16 * k_), 0, 0.42, (0, 0, 255), 1)
    p = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7i/draw/predfail_{tag}_f{i}.jpg'; cv2.imwrite(p, np.hstack([im, r])); out.append(p)
print('\n'.join(out))
