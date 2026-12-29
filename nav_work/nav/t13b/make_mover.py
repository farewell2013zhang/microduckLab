"""t13b/make_mover.py SEED COLOUR SCALE TEX: design 055 T13b mover for a TRAINING recording (seeds 1001+, never eval).
Path as T11 (t2/mover_path.py from e/start.py's start, then the 5 m leash of t11/mover_t11.py), plus appearance variety
(no known class): rgba from COLOUR (saturated hues the apartment hardly has, so colour truth can separate them; 'orange' =
the eval box), size = (0.45, 0.20, 0.25) x SCALE x per-axis jitter 0.85-1.15, TEX=1: t7t/mover_tex.png recoloured
(pixel = colour x the texture's brightness gain, hue kept). The truth band (hsv_lo/hsv_hi) is stored for truth_13b.py."""
import sys, json, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; PY = '/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python'
seed, col, scale, tex = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
assert seed >= 1001, 'training seeds are 1001+ (63-999 reserved for evaluation)'
C = dict(orange=(0.85, 0.45, 0.15), green=(0.20, 0.70, 0.25), violet=(0.45, 0.20, 0.85), magenta=(0.80, 0.20, 0.60),
         lime=(0.60, 0.85, 0.15), teal=(0.15, 0.70, 0.65), red=(0.80, 0.12, 0.12), blue=(0.15, 0.35, 0.85))[col]
start = subprocess.check_output([PY, f'{N}/e/start.py', str(seed)], text=True).strip()
raw = f'{N}/t13b/mover_raw_s{seed}.json'
subprocess.check_call([PY, f'{N}/t2/mover_path.py', str(seed), start, raw], stdout=subprocess.DEVNULL)
src = open(f'{N}/t11/mover_t11.py').read().replace('/t11/mover_raw_s', '/t13b/mover_raw_s')
out = f'{N}/t13b/mover_l_s{seed}.json'
sys.argv = ['mover', str(seed), out, '5']; exec(compile(src, 'mover_t11', 'exec'))
m = json.load(open(out))
rng = np.random.default_rng(seed)
m['size'] = [round(0.45 * scale * rng.uniform(0.85, 1.15), 3), round(0.20 * scale * rng.uniform(0.85, 1.15), 3), round(0.25 * scale * rng.uniform(0.85, 1.15), 3)]
m['rgba'] = list(C) + [1.0]
hsv = cv2.cvtColor(np.uint8([[[255 * C[2], 255 * C[1], 255 * C[0]]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
if col == 'orange': lo, hi = [5, 180, 40], [16, 255, 255]          # the eval truth band (t7/truth.py)
else: lo, hi = [int(hsv[0]) - 6, max(90, int(0.55 * hsv[1])), 40], [int(hsv[0]) + 6, 255, 255]
m['hsv_lo'], m['hsv_hi'], m['colour'] = lo, hi, col
if tex:
    t = cv2.imread(f'{N}/t7t/mover_tex.png').astype(np.float32)        # orange x gain
    g = t.mean(-1) / (255 * np.mean((0.85, 0.45, 0.15)))
    rec = np.clip(g[..., None] * 255 * np.array([C[2], C[1], C[0]], np.float32), 0, 255).astype(np.uint8)
    p = f'{N}/t13b/mover_tex_s{seed}.png'; cv2.imwrite(p, rec); m['tex'] = p
json.dump(m, open(out, 'w'))
print('seed', seed, col, 'size', m['size'], 'hsv', lo, hi, 'tex', tex)
