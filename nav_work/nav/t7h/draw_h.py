"""t7h/draw_h.py MODE N: N examples per T7h error class (hidden mover, coasting): 'falselock_coast' (episode never on the
mover) and 'truelock_coast' (episode was on the mover, prediction > 10 deg off), at the middle of the longest such runs.
original | result: red cross = tracker point (red arrow at the border if off the picture), green = true mover centre
projection (green arrow if off), text = bearing error. Out t7h/draw/CLASS_TAG_fI.jpg."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, RUNS
mode, N = sys.argv[1], int(sys.argv[2])
TAGS = ['t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9']
cand = {'falselock_coast': [], 'truelock_coast': []}
for tag in TAGS:
    z = np.load(f'frames_{tag}_{mode}.npz'); trk, vis, on, herr, coast = (z[k] for k in ('trk', 'vis', 'on', 'herr', 'coast'))
    n = len(trk); i = 0
    while i < n:
        if not trk[i]: i += 1; continue
        j = i
        while j < n and trk[j]: j += 1
        bad = coast & ~vis & ~(herr <= 10)
        ever = np.cumsum(on[i:j]) > 0
        for c, m in (('falselock_coast', bad[i:j] & ~on[i:j].any()), ('truelock_coast', bad[i:j] & ever)):
            k = 0
            while k < j - i:
                if m[k]:
                    e = k
                    while e < j - i and m[e]: e += 1
                    cand[c].append((e - k, tag, i + (k + e) // 2)); k = e
                else: k += 1
        i = j
def arrow_or_cross(im, x, y, col):
    if 0 <= x < 360 and 0 <= y < 640 and np.isfinite(x):
        cv2.drawMarker(im, (int(x), int(y)), col, cv2.MARKER_CROSS, 26, 3)
    elif np.isfinite(x):
        cx, cy = 180, 320; d = np.array([x - cx, y - cy]); d = d / max(np.abs(d / [170, 310]).max(), 1e-9)
        cv2.arrowedLine(im, (int(cx + 0.8 * d[0]), int(cy + 0.8 * d[1])), (int(cx + d[0]), int(cy + d[1])), col, 3, tipLength=0.4)
out = []
for c, L in cand.items():
    L.sort(reverse=True); seen = set()
    for dur, tag, i in L:
        if tag in seen: continue
        seen.add(tag)
        D = load(tag); Z = np.load(f'{RUNS}/{tag}.truth.npz'); z = np.load(f'frames_{tag}_{mode}.npz')
        K = json.loads(open(f'{RUNS}/{tag}.trk_{mode}.jsonl').readlines()[i])
        im = cv2.imread(D['F']['path'][i]); r = im.copy()
        arrow_or_cross(r, Z['pu'][i] if Z['front'][i] > 0 else np.nan, Z['pv'][i], (0, 255, 0))
        arrow_or_cross(r, z['u'][i], z['v'][i], (0, 0, 255))
        for k_, s in enumerate([f'{c} {tag} f{i}', f'err {z["herr"][i]:.0f}deg run {dur / 16.67:.1f}s miss {K["misses"]}',
                                f'trk u,v {z["u"][i]:.0f},{z["v"][i]:.0f} {K["path"]}', f'mover d {Z["dist"][i]:.1f}m v {Z["speed"][i]:.2f} px {int(Z["npx"][i])}']):
            cv2.putText(r, s, (4, 16 + 16 * k_), 0, 0.42, (0, 0, 255), 1)
        p = f'draw/{c}_{tag}_f{i}.jpg'; cv2.imwrite(p, np.hstack([im, r])); out.append(p)
        if len([x for x in out if c in x]) >= N: break
print('\n'.join('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7h/' + p for p in out))
