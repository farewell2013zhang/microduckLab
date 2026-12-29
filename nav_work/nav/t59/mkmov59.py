"""t59/mkmov59.py: mover files for the T59 fresh held-out set (seeds 280-283); copy of t54rec/mkmov54.py = t21/mkmov + t21/mover_t21 recipe (t2/mover_path raw start,
grid, leash) + per-seed look/behaviour keys read by body_server (rgba, tex, tex_rep, v_range, stop_p, stop_s, yaw_rate, light, leash).
Writes t59/mover_l_sSEED.json and a copy in t34/mover_l_sSEED.json (new names only; render44 / run_t34.sh read there)."""
import sys, json, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; PY = sys.executable
TEX = '/Users/samsung-pc/MicroduckLab/vision-sim/data/photo_tex_test/img/'
T59TEX = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t59/tex/'
V = {
 280: dict(shape='cylinder', size=[0.32, 0.32, 0.42], tex=T59TEX + 'item__wooden_barrel.png', tex_rep=3.0, v_range=[0.3, 0.9], stop_p=0.5, stop_s=[2, 6], yaw_rate=150.0, leash=5.0,
           light=dict(scale=0.7, head=0.7, ambient=0.9, tint=[0.85, 0.9, 1.1]),
           note='wooden-barrel textured CYLINDER r 0.16 h 0.42, medium speed, stop-and-go, dim cool light'),
 281: dict(size=[0.40, 0.28, 0.20], tex=T59TEX + 'fabric__curly_teddy_checkered.png', tex_rep=3.0, v_range=[0.5, 1.2], stop_p=0.4, stop_s=[1, 5], yaw_rate=200.0, leash=4.0,
           light=dict(scale=1.3, head=1.1, ambient=1.1, tint=[1.1, 1.0, 0.85], dir=[-0.4, 0.5, -1.0]),
           note='low flat box with checkered teddy-fabric texture, fast, bright warm light, turned sun direction'),
 282: dict(shape='ellipsoid', size=[0.45, 0.30, 0.30], rgba=[0.30, 0.38, 0.55, 1.0], v_range=[0.3, 0.8], stop_p=0.6, stop_s=[3, 10], yaw_rate=150.0, leash=5.0,
           light=dict(scale=1.0, head=0.9, ambient=1.0, dir=[0.3, 0.6, -1.0]),
           note='blue-grey ELLIPSOID 0.45x0.30x0.30 (no edges), medium speed, longer stops, sun direction turned'),
 283: dict(shape='cylinder', size=[0.24, 0.24, 0.30], rgba=[0.92, 0.92, 0.90, 1.0], v_range=[0.15, 0.25], stop_p=0.5, stop_s=[2, 6], yaw_rate=60.0, leash=4.0,
           note='SLOW white CYLINDER r 0.12 h 0.30, 0.15-0.25 m/s, stop-and-go, default light'),
}
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, drop, r, x0, y0 = T['occ'].astype(bool), T['drop'].astype(bool), float(T['res']), float(T['x0']), float(T['y0'])
dist = cv2.distanceTransform((~(occ | drop)).astype(np.uint8), cv2.DIST_L2, 5) * r
GR = 0.05
walk = cv2.resize((dist >= 0.15).astype(np.uint8), (int(9.0 / GR), int(7.0 / GR)), interpolation=cv2.INTER_NEAREST)
h, w = walk.shape
for s, v in V.items():
    if len(sys.argv) > 1 and str(s) not in sys.argv[1:]: continue
    st = subprocess.run([PY, f'{N}/e/start.py', str(s)], capture_output=True, text=True).stdout.strip()
    raw = f'{N}/t59/mover_raw_s{s}.json'
    subprocess.run([PY, f'{N}/t2/mover_path.py', str(s), st, raw], check=True, capture_output=True)
    m = json.load(open(raw))
    m['grid'] = {'res': GR, 'x0': x0, 'y0': y0, 'w': w, 'h': h, 'walk': ''.join('1' if q else '0' for q in walk.ravel())}
    m['detour'] = True
    sx, sy = m['start']; m['t'], m['x'], m['y'] = [0.0, 20.0], [sx, sx], [sy, sy]
    m.update({k: x for k, x in v.items() if k != 'note'})
    for d in (f'{N}/t59/mover_l_s{s}.json', f'{N}/t34/mover_l_s{s}.json'):
        assert d.endswith(f'_s{s}.json'); json.dump(m, open(d, 'w'))
    print(s, 'robot start', st, 'mover start', m['start'], 'size', m['size'], v['note'])
