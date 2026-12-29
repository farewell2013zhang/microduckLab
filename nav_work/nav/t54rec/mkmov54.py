"""t54rec/mkmov54.py: mover files for the fresh held-out set (seeds 270 271 272) = t21/mkmov + t21/mover_t21 recipe (t2/mover_path raw start,
grid, leash) + per-seed look/behaviour keys read by body_server (rgba, tex, tex_rep, v_range, stop_p, stop_s, yaw_rate, light, leash).
Writes t54rec/mover_l_sSEED.json and a copy in t34/mover_l_sSEED.json (new names only; render44 / run_t34.sh read there)."""
import sys, json, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; PY = sys.executable
TEX = '/Users/samsung-pc/MicroduckLab/vision-sim/data/photo_tex_test/img/'
V = {
 270: dict(size=[0.70, 0.40, 0.30], rgba=[0.74, 0.52, 0.26, 1.0], v_range=[0.15, 0.5], stop_p=0.7, stop_s=[2, 8], yaw_rate=90.0, leash=5.0,
           note='large floor-coloured (tan, near the apartment floor) box, slow, stop-and-go, default light'),
 271: dict(size=[0.25, 0.12, 0.18], tex='/Users/samsung-pc/MicroduckLab/nav_work/nav/t54rec/tex/fabric__denim_fabric_03.png', tex_rep=4.0, v_range=[0.8, 1.5], stop_p=0.3, stop_s=[1, 4], yaw_rate=260.0, leash=3.0,
           light=dict(scale=0.55, head=0.6, ambient=0.8, tint=[1.0, 0.9, 0.75]),
           note='small denim-textured box, fast, rare short stops, leash 3 m (stays near the robot), dim warm light'),
 272: dict(size=[0.30, 0.30, 0.50], rgba=[0.12, 0.12, 0.14, 1.0], v_range=[0.4, 0.9], stop_p=1.0, stop_s=[60, 150], yaw_rate=150.0, leash=5.0,
           light=dict(scale=1.4, head=1.2, ambient=1.2, tint=[0.85, 0.95, 1.1], dir=[0.5, -0.3, -1.0]),
           note='tall dark box, EVERY leg followed by a 60-150 s stop (long still periods, false-alarm test), bright cool light, turned sun direction'),
 275: dict(size=[0.45, 0.2, 0.25], rgba=[0.76, 0.54, 0.27, 1.0], v_range=[0.3, 1.0], stop_p=1.0, stop_s=[30, 120], yaw_rate=150.0, leash=5.0,
           note='STILL run: robot stands, head fixed; floor-coloured box, every leg followed by a 30-120 s stop'),
 276: dict(size=[0.35, 0.25, 0.30], rgba=[0.20, 0.60, 0.30, 1.0], v_range=[0.3, 0.8], stop_p=1.0, stop_s=[60, 200], yaw_rate=150.0, leash=5.0,
           note='PEER run: robot stands, head scans; green box, every leg followed by a 60-200 s stop (few passes)'),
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
    raw = f'{N}/t54rec/mover_raw_s{s}.json'
    subprocess.run([PY, f'{N}/t2/mover_path.py', str(s), st, raw], check=True, capture_output=True)
    m = json.load(open(raw))
    m['grid'] = {'res': GR, 'x0': x0, 'y0': y0, 'w': w, 'h': h, 'walk': ''.join('1' if q else '0' for q in walk.ravel())}
    m['detour'] = True
    sx, sy = m['start']; m['t'], m['x'], m['y'] = [0.0, 20.0], [sx, sx], [sy, sy]
    m.update({k: x for k, x in v.items() if k != 'note'})
    for d in (f'{N}/t54rec/mover_l_s{s}.json', f'{N}/t34/mover_l_s{s}.json'):
        assert d.endswith(f'_s{s}.json'); json.dump(m, open(d, 'w'))
    print(s, 'robot start', st, 'mover start', m['start'], 'size', m['size'], v['note'])
