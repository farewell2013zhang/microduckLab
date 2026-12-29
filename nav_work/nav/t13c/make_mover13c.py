"""t13c/make_mover13c.py SEED: design 055 T13c mover for a TRAINING recording (seeds 1010+, never eval). As t13b/make_mover.py
(T11 path + 5 m leash) with more variety, all drawn from the seed: colour from HSV (hue in 32-98 or 128-172 = hues the
apartment hardly has (t9b s47 histogram), never the eval orange or the held-out blue; sat .55-1, val .55-.95), size
(0.45, 0.20, 0.25) x U(.5, 1.6) x per-axis U(.7, 1.4), texture p .5 (t7t mover_tex or a tex_iwork photo, grey gain clamped
.65-1.35 times the colour so the hue band stays; 1-4 repeats / m), lighting (body_server "light": scale .65-1.35, headlight
.6-1.3, ambient .6-1.4, directional light tilted up to 35 deg, tint +-5 %), legs: v_range normal (.3, 1.2) / slow (.1, .5) /
fast (.5, 1.5), stops: normal (p .5, 2-15 s) or still-heavy (p .85, 5-30 s; more still-target clips)."""
import sys, json, glob, colorsys, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; PY = '/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python'
seed = int(sys.argv[1]); assert seed >= 1010, 'T13c training seeds are 1010+'
rng = np.random.default_rng(seed + 13000)
start = subprocess.check_output([PY, f'{N}/e/start.py', str(seed)], text=True).strip()
raw = f'{N}/t13c/mover_raw_s{seed}.json'
subprocess.check_call([PY, f'{N}/t2/mover_path.py', str(seed), start, raw], stdout=subprocess.DEVNULL)
src = open(f'{N}/t11/mover_t11.py').read().replace('/t11/mover_raw_s', '/t13c/mover_raw_s')
out = f'{N}/t13c/mover_l_s{seed}.json'
sys.argv = ['mover', str(seed), out, '5']; exec(compile(src, 'mover_t11', 'exec'))
m = json.load(open(out))
h = int(rng.integers(32, 99)) if rng.random() < 0.5 else int(rng.integers(128, 173))
sat, val = rng.uniform(0.55, 1.0), rng.uniform(0.55, 0.95)
C = colorsys.hsv_to_rgb(h / 180.0, sat, val)
sc = rng.uniform(0.5, 1.6)
m['size'] = [round(b * sc * rng.uniform(0.7, 1.4), 3) for b in (0.45, 0.20, 0.25)]
m['rgba'] = [round(c, 4) for c in C] + [1.0]
hsv = cv2.cvtColor(np.uint8([[[255 * C[2], 255 * C[1], 255 * C[0]]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
lo, hi = [int(hsv[0]) - 6, max(90, int(0.55 * hsv[1])), 40], [int(hsv[0]) + 6, 255, 255]
m['hsv_lo'], m['hsv_hi'], m['colour'] = lo, hi, f'h{h}_s{sat:.2f}_v{val:.2f}'
tex = 'none'
if rng.random() < 0.5:
    fs = sorted(glob.glob('/Users/samsung-pc/MicroduckLab/vision-sim/data/tex_iwork/*.jpg'))
    tex = f'{N}/t7t/mover_tex.png' if rng.random() < 0.3 else fs[int(rng.integers(len(fs)))]
    t = cv2.imread(tex).astype(np.float32); t = cv2.resize(t, (512, 512))
    g = np.clip(t.mean(-1) / max(t.mean(), 1.0), 0.65, 1.35)
    rec = np.clip(g[..., None] * 255 * np.array([C[2], C[1], C[0]], np.float32), 0, 255).astype(np.uint8)
    p = f'{N}/t13c/mover_tex_s{seed}.png'; cv2.imwrite(p, rec); m['tex'] = p; m['tex_rep'] = round(float(rng.uniform(1, 4)), 2)
a, b = np.radians(rng.uniform(0, 35)), rng.uniform(0, 2 * np.pi)
m['light'] = dict(scale=round(rng.uniform(0.65, 1.35), 3), head=round(rng.uniform(0.6, 1.3), 3), ambient=round(rng.uniform(0.6, 1.4), 3),
                  dir=[round(np.sin(a) * np.cos(b), 3), round(np.sin(a) * np.sin(b), 3), round(-np.cos(a), 3)],
                  tint=[round(rng.uniform(0.95, 1.05), 3) for _ in range(3)])
sp = ['normal', 'slow', 'fast'][int(rng.integers(3))]
m['v_range'] = dict(normal=[0.3, 1.2], slow=[0.1, 0.5], fast=[0.5, 1.5])[sp]
still = rng.random() < 0.35
m['stop_p'], m['stop_s'] = (0.85, [5, 30]) if still else (0.5, [2, 15])
json.dump(m, open(out, 'w'))
print('seed', seed, m['colour'], 'size', m['size'], 'tex', tex.split('/')[-1], m.get('tex_rep'), 'light', m['light']['scale'], 'speed', sp, 'still-heavy', still)
